/* SPDX-License-Identifier: BSD-3-Clause
 * Standard PETSc AIJ/KSP 3D Dirichlet Poisson problem; PC selected by CLI.
 * n=64: 262144 unknowns, 1810432 nonzeros, ~23 MB raw CSR.
 * Matrix + Krylov vectors + AMG are expected to remain below 1 GiB.
 */
#include <petscksp.h>
#include <stdio.h>

int main(int argc, char **argv)
{
  Mat A;
  Vec b, x, residual, reference;
  KSP ksp;
  PC pc;
  PetscInt n = 64, N, start, end, its[3];
  PetscMPIInt size;
  PetscLogDouble before, after, setup_seconds, warmup_seconds, times[3], sorted[3];
  PetscReal norm_b, norm_r, norm_ref, relative_error = -1, rtol;
  PetscBool have_reference = PETSC_FALSE, have_solution = PETSC_FALSE, show_view = PETSC_FALSE;
  char metrics[PETSC_MAX_PATH_LEN] = "metrics.json", solution[PETSC_MAX_PATH_LEN], ref_path[PETSC_MAX_PATH_LEN];
  const char *pc_type, *ksp_type;
  KSPConvergedReason reason;
  FILE *out;

  PetscCall(PetscInitialize(&argc, &argv, NULL, "3D Poisson: -n 64 -ksp_type fgmres -pc_type gamg|amgx\n"));
  PetscCallMPI(MPI_Comm_size(PETSC_COMM_WORLD, &size));
  PetscCheck(size == 1, PETSC_COMM_WORLD, PETSC_ERR_SUP, "This demo validates a single MPI rank and one GPU");
  PetscCall(PetscOptionsGetInt(NULL, NULL, "-n", &n, NULL));
  PetscCheck(n >= 2 && n <= 128, PETSC_COMM_WORLD, PETSC_ERR_ARG_OUTOFRANGE, "Use 2 <= n <= 128");
  PetscCall(PetscOptionsGetString(NULL, NULL, "-metrics", metrics, sizeof(metrics), NULL));
  PetscCall(PetscOptionsGetString(NULL, NULL, "-solution", solution, sizeof(solution), &have_solution));
  PetscCall(PetscOptionsGetString(NULL, NULL, "-reference_solution", ref_path, sizeof(ref_path), &have_reference));
  PetscCall(PetscOptionsGetBool(NULL, NULL, "-demo_view", &show_view, NULL));
  N = n * n * n;
  PetscCall(MatCreateAIJ(PETSC_COMM_WORLD, PETSC_DECIDE, PETSC_DECIDE, N, N, 7, NULL, 7, NULL, &A));
  PetscCall(MatSetOption(A, MAT_SYMMETRIC, PETSC_TRUE));
  PetscCall(MatSetOption(A, MAT_SPD, PETSC_TRUE));
  PetscCall(MatGetOwnershipRange(A, &start, &end));
  PetscCall(MatCreateVecs(A, &x, &b));
  for (PetscInt row = start; row < end; ++row) {
    PetscInt i = row % n, j = (row / n) % n, k = row / (n * n), cols[7], count = 0;
    PetscScalar values[7];
    cols[count] = row; values[count++] = 6.0;
    if (i > 0) { cols[count] = row - 1; values[count++] = -1.0; }
    if (i + 1 < n) { cols[count] = row + 1; values[count++] = -1.0; }
    if (j > 0) { cols[count] = row - n; values[count++] = -1.0; }
    if (j + 1 < n) { cols[count] = row + n; values[count++] = -1.0; }
    if (k > 0) { cols[count] = row - n * n; values[count++] = -1.0; }
    if (k + 1 < n) { cols[count] = row + n * n; values[count++] = -1.0; }
    PetscCall(MatSetValues(A, 1, &row, count, cols, values, INSERT_VALUES));
    /* Nonuniform positive source; h^2 is moved to the RHS. */
    PetscScalar source = (1.0 + 0.1 * ((i + 3 * j + 5 * k) % 11)) / ((n + 1.0) * (n + 1.0));
    PetscCall(VecSetValue(b, row, source, INSERT_VALUES));
  }
  PetscCall(MatAssemblyBegin(A, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(A, MAT_FINAL_ASSEMBLY));
  PetscCall(VecAssemblyBegin(b));
  PetscCall(VecAssemblyEnd(b));
  PetscCall(VecSet(x, 0));
  PetscCall(KSPCreate(PETSC_COMM_WORLD, &ksp));
  PetscCall(KSPSetOperators(ksp, A, A));
  PetscCall(KSPSetType(ksp, KSPFGMRES));
  PetscCall(KSPSetTolerances(ksp, 1e-8, PETSC_DEFAULT, PETSC_DEFAULT, 1000));
  PetscCall(KSPSetFromOptions(ksp));
  PetscCall(KSPSetInitialGuessNonzero(ksp, PETSC_FALSE));
  PetscCall(KSPGetPC(ksp, &pc));
  PetscCall(PCGetType(pc, &pc_type));
  PetscCall(KSPGetType(ksp, &ksp_type));
  PetscCall(PetscTime(&before));
  PetscCall(KSPSetUp(ksp));
  PetscCall(PetscTime(&after)); setup_seconds = after - before;
  PetscCall(PetscTime(&before));
  PetscCall(KSPSolve(ksp, b, x));
  PetscCall(PetscTime(&after)); warmup_seconds = after - before;
  PetscCall(KSPGetConvergedReason(ksp, &reason));
  PetscCheck(reason > 0, PETSC_COMM_WORLD, PETSC_ERR_NOT_CONVERGED, "Warmup did not converge: %d", (int)reason);
  for (PetscInt repeat = 0; repeat < 3; ++repeat) {
    PetscCall(VecSet(x, 0));
    PetscCallMPI(MPI_Barrier(PETSC_COMM_WORLD));
    PetscCall(PetscTime(&before));
    PetscCall(KSPSolve(ksp, b, x));
    PetscCallMPI(MPI_Barrier(PETSC_COMM_WORLD));
    PetscCall(PetscTime(&after)); times[repeat] = after - before;
    PetscCall(KSPGetIterationNumber(ksp, &its[repeat]));
    PetscCall(KSPGetConvergedReason(ksp, &reason));
    PetscCheck(reason > 0, PETSC_COMM_WORLD, PETSC_ERR_NOT_CONVERGED, "Solve did not converge: %d", (int)reason);
    sorted[repeat] = times[repeat];
  }
  for (int i = 0; i < 3; ++i) for (int j = i + 1; j < 3; ++j) if (sorted[j] < sorted[i]) { double swap = sorted[i]; sorted[i] = sorted[j]; sorted[j] = swap; }
  PetscCall(VecDuplicate(b, &residual));
  PetscCall(MatMult(A, x, residual));
  PetscCall(VecAXPY(residual, -1.0, b));
  PetscCall(VecNorm(residual, NORM_2, &norm_r));
  PetscCall(VecNorm(b, NORM_2, &norm_b));
  PetscCall(KSPGetTolerances(ksp, &rtol, NULL, NULL, NULL));
  PetscCheck(norm_r / norm_b <= 2 * rtol, PETSC_COMM_WORLD, PETSC_ERR_NOT_CONVERGED, "True relative residual %g exceeds requested tolerance", (double)(norm_r / norm_b));
  if (have_reference) {
    PetscViewer viewer;
    PetscCall(VecDuplicate(x, &reference));
    PetscCall(PetscViewerBinaryOpen(PETSC_COMM_WORLD, ref_path, FILE_MODE_READ, &viewer));
    PetscCall(VecLoad(reference, viewer));
    PetscCall(PetscViewerDestroy(&viewer));
    PetscCall(VecNorm(reference, NORM_2, &norm_ref));
    PetscCall(VecAXPY(reference, -1.0, x));
    PetscCall(VecNorm(reference, NORM_2, &relative_error));
    relative_error /= norm_ref;
    PetscCall(VecDestroy(&reference));
  }
  if (have_solution) {
    PetscViewer viewer;
    PetscCall(PetscViewerBinaryOpen(PETSC_COMM_WORLD, solution, FILE_MODE_WRITE, &viewer));
    PetscCall(VecView(x, viewer));
    PetscCall(PetscViewerDestroy(&viewer));
  }
  PetscCall(PetscFOpen(PETSC_COMM_WORLD, metrics, "w", &out));
  fprintf(out, "{\n  \"grid\": [%d,%d,%d], \"dof\": %d, \"nnz\": %d,\n", (int)n, (int)n, (int)n, (int)N, (int)(7*N-6*n*n));
  fprintf(out, "  \"ksp_type\": \"%s\", \"pc_type\": \"%s\", \"mpi_ranks\": %d,\n", ksp_type, pc_type, (int)size);
  fprintf(out, "  \"setup_seconds\": %.17g, \"warmup_seconds\": %.17g,\n", (double)setup_seconds, (double)warmup_seconds);
  fprintf(out, "  \"steady_seconds\": [%.17g,%.17g,%.17g], \"median_seconds\": %.17g,\n", (double)times[0], (double)times[1], (double)times[2], (double)sorted[1]);
  fprintf(out, "  \"iterations\": [%d,%d,%d], \"converged_reason\": %d, \"true_relative_residual\": %.17g,\n", (int)its[0], (int)its[1], (int)its[2], (int)reason, (double)(norm_r / norm_b));
  if (have_reference) fprintf(out, "  \"relative_l2_error_vs_cpu\": %.17g\n}\n", (double)relative_error);
  else fprintf(out, "  \"relative_l2_error_vs_cpu\": null\n}\n");
  PetscCall(PetscFClose(PETSC_COMM_WORLD, out));
  PetscCall(PetscPrintf(PETSC_COMM_WORLD, "%s: %d iterations, median %.6f s, true relative residual %.3e\n", pc_type, (int)its[2], (double)sorted[1], (double)(norm_r / norm_b)));
  /* Keep diagnostic viewing outside all measured KSPSolve intervals. */
  if (show_view) PetscCall(KSPView(ksp, PETSC_VIEWER_STDOUT_WORLD));
  PetscCall(VecDestroy(&residual));
  PetscCall(KSPDestroy(&ksp));
  PetscCall(VecDestroy(&x));
  PetscCall(VecDestroy(&b));
  PetscCall(MatDestroy(&A));
  PetscCall(PetscFinalize());
  return 0;
}
