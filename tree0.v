module tree0 (
    input wire [11:0] f27,
    input wire [11:0] f23,
    input wire [11:0] f20,
    output wire signed [7:0] leaf_output

);

wire n0 = (f27 < 12'd2004);
wire n1 = (f23 < 12'd931);
wire n2 = (f20 < 12'd1687);

localparam signed [7:0] L3 =  8'sd70;   
localparam signed [7:0] L4 = -8'sd45;  
localparam signed [7:0] L5 =  8'sd18;  
localparam signed [7:0] L6 = -8'sd72;  

assign leaf_output = n0 ? (n1 ? L3 : L4) : (n2 ? L5 : L6);

endmodule
