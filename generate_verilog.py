import json


with open("quantized_model.json", "r") as f:
    quantized_model = json.load(f)
    used_features = quantized_model["used_features"]
    feature_bits = quantized_model['feature_bits'] 
    leaf_bits = quantized_model['leaf_bits']                     

def emit_comparators(node, t, feature_bits):
    """Return a LIST of Verilog comparator lines, one per internal node of tree t."""
    # Base case: a leaf has no comparison, so it adds no lines.
    if "leaf" in node:
        return []

    # This node's own line. node['split'] is already 'f27', the same as the port name.
    lines = [f"wire t{t}_n{node['nodeid']} = ({node['split']} < {feature_bits}'d{node['threshold_q']});"]

    # Recursive case: add every line that comes back from both children.
    for child in node["children"]:
        lines += emit_comparators(child, t, feature_bits)
    return lines

def emit_mux(node, t, leaf_bits):
    """Return ONE string: the nested ?: expression for this node and everything below it."""
    # Base case: a leaf is just its constant.
    # The minus goes in front of the whole sized constant: -8'sd45, never 8'sd-45.
    if "leaf" in node:
        value = node["leaf_q"]
        sign = "-" if value < 0 else ""
        return f"{sign}{leaf_bits}'sd{abs(value)}"

    # Find the yes and no children by nodeid, not by list position.
    children = {child["nodeid"]: child for child in node["children"]}

    # Recursive case: build each subtree's string, then put this node's mux around them.
    yes_expr = emit_mux(children[node["yes"]], t, leaf_bits)
    no_expr = emit_mux(children[node["no"]], t, leaf_bits)
    return f"t{t}_n{node['nodeid']} ? ({yes_expr}) : ({no_expr})"


comparators = []
mux = []
for index, tree in enumerate(quantized_model['trees']):
    comparators.append(emit_comparators(tree,index,quantized_model["feature_bits"]))
    mux.append(emit_mux(tree, index, quantized_model["leaf_bits"]))
# print('comparators',comparators)
# print('mux', mux)

def emit_model(quantized_model):
    feature_bits = quantized_model['feature_bits']
    leaf_bits = quantized_model["leaf_bits"]
    sum_bits = quantized_model["sum_bits"]
    extend = sum_bits - leaf_bits
    sign_bit = leaf_bits - 1

    with open("xgb_model.v", "w") as out:
        leaf_names = []
        out.write("`default_nettype none\n\n")
        out.write("module xgb_model (\n")
        for feature_number in quantized_model["used_features"]:
            out.write(f"input wire [{feature_bits-1}:0] f{feature_number},\n")
        out.write(f"output wire signed [{sum_bits-1}:0] sum,\n")
        out.write(f"output wire class_out\n")
        out.write(f");\n\n")
        for t, tree in enumerate(quantized_model["trees"]):
            for comparator in emit_comparators(tree, t, feature_bits):
                out.write(comparator + "\n")
            out.write(f"wire signed [{sum_bits-1}:0] t{t}_leaf = {emit_mux(tree, t, sum_bits)};\n\n")
            leaf_names.append(f"t{t}_leaf")
        terms = []
        for leaf_name in leaf_names:
            terms.append("$signed({{" + str(extend) + "{" + f"{leaf_name}[{sign_bit}]" + "}}, " + leaf_name + "})")
        out.write(f"assign sum = {' + '.join(leaf_names)};\n")
        out.write(f"assign class_out = (sum > {quantized_model['sum_bits']}'sd0);\n")
        out.write("\n")
        out.write("endmodule\n")
        out.write("\n")
        out.write("`default_nettype wire\n")
        out.write("\n")
emit_model(quantized_model)


"""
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
"""

