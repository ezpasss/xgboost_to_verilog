`default_nettype none

module xgb_model (
input wire [11:0] f7,
input wire [11:0] f16,
input wire [11:0] f20,
input wire [11:0] f22,
input wire [11:0] f23,
input wire [11:0] f27,
output wire signed [9:0] sum,
output wire class_out
);

wire t0_n0 = (f27 < 12'd2004);
wire t0_n1 = (f23 < 12'd931);
wire t0_n2 = (f20 < 12'd1687);
wire signed [9:0] t0_leaf = t0_n0 ? (t0_n1 ? (10'sd70) : (-10'sd45)) : (t0_n2 ? (10'sd18) : (-10'sd72));

wire t1_n0 = (f7 < 12'd1033);
wire t1_n1 = (f20 < 12'd1913);
wire t1_n2 = (f22 < 12'd1868);
wire signed [9:0] t1_leaf = t1_n0 ? (t1_n1 ? (10'sd57) : (-10'sd11)) : (t1_n2 ? (-10'sd5) : (-10'sd59));

wire t2_n0 = (f27 < 12'd2004);
wire t2_n1 = (f20 < 12'd1913);
wire t2_n2 = (f16 < 12'd1238);
wire signed [9:0] t2_leaf = t2_n0 ? (t2_n1 ? (10'sd48) : (-10'sd18)) : (t2_n2 ? (-10'sd47) : (10'sd30));

assign sum = t0_leaf + t1_leaf + t2_leaf;
assign class_out = (sum > 10'sd0);

endmodule

`default_nettype wire

