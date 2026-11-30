`default_nettype none

module tb_xgb_model;
    reg [11:0] f7;
    reg [11:0] f16;
    reg [11:0] f20;
    reg [11:0] f22;
    reg [11:0] f23;
    reg [11:0] f27;
    wire signed [9:0] sum;
    wire class_out;

    xgb_model dut (
        .f7(f7),
        .f16(f16),
        .f20(f20),
        .f22(f22),
        .f23(f23),
        .f27(f27),
        .sum(sum),
        .class_out(class_out)
    );

    integer file_handle;
    integer n_read;
    integer curr_row; 
    integer passed, failed;
    integer sumq;
    integer pred_class;
    integer p_f7, p_f16, p_f20, p_f22, p_f23, p_f27;

    initial begin
        passed = 0;
        failed = 0;
        curr_row = 0;

        file_handle = $fopen("test_vectors.txt", "r");
        if (file_handle == 0) begin
            $display("ERROR: could not open test_vectors.txt (run vvp from the folder it's in)");
            $finish;
        end

        while (!$feof(file_handle)) begin
            n_read = $fscanf(file_handle, "%d %d %d %d %d %d %d %d\n", p_f7, p_f16, p_f20, p_f22, p_f23, p_f27, sumq, pred_class);

            if (n_read == 8) begin
                f7 = p_f7;
                f16 = p_f16;
                f20 = p_f20;
                f22 = p_f22;
                f23 = p_f23;
                f27 = p_f27;

                #1;

                if (sum !== sumq || class_out !== pred_class) begin
                    failed = failed + 1;
                    if (failed <= 5)
                        $display("MISMATCH row %0d: f7=%0d f16=%0d f20=%0d f22=%0d f23=%0d f27=%0d | sum got %0d exp %0d | class got %0d exp %0d",
                                 curr_row, f7, f16, f20, f22, f23, f27, sum, sumq, class_out, pred_class);
                end else begin
                    passed = passed + 1;
                end
                curr_row = curr_row + 1;
            end
        end
        $fclose(file_handle);
        $display("%0d / %0d passed, %0d failed", passed, curr_row, failed);
        if (failed == 0) $display("PASS");
        else             $display("FAIL");
        $finish;
    end

endmodule

`default_nettype wire