OPENQASM 2.0;
include "qelib1.inc";
qreg q0[2];
creg c0[2];
h q0[0];
measure q0 -> c0;
if(c0==0) x q0[1];
