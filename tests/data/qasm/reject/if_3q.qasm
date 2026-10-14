// 契约夹具：动态电路（conditional 'if'）必须被前端拒绝并定位。
// 手写文件——MQT 七族均为幺正电路，无法生成动态电路，故该夹具不入
// 语料生成链，替代原 bmqsim/cc_n24.qasm 的拒绝角色（拒绝语义与规模无关）。
OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];
creg c[3];
h q[0];
cx q[0], q[2];
measure q[0] -> c[0];
if(c==1) x q[1];
