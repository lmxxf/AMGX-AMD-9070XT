set pagination off
set breakpoint pending on
break cudaLaunchKernel
commands
silent
printf "KERNEL %p ", $x0
info symbol $x0
continue
end
catch throw
run
bt 5
