# Filelist for Complete End-to-End Edge LLM Transformer Layer TB (Prefill + Decode)
# Paths are relative to sim/
+incdir+../01_snax_llm_fp4_subsystem

../01_snax_llm_fp4_subsystem/fp4_mult_lut.sv
../01_snax_llm_fp4_subsystem/compressor_4to2.sv
../01_snax_llm_fp4_subsystem/dot_product_16.sv
../01_snax_llm_fp4_subsystem/vsq_rescaler_32b.sv
../01_snax_llm_fp4_subsystem/log8_fp4_arith_units.sv
../01_snax_llm_fp4_subsystem/softmax_requantizer.sv
../01_snax_llm_fp4_subsystem/l_accumulator.sv
../01_snax_llm_fp4_subsystem/slq_encoder.sv
../01_snax_llm_fp4_subsystem/log8_fp4_mac_array.sv
../01_snax_llm_fp4_subsystem/latch_array_grp.sv
../01_snax_llm_fp4_subsystem/log8llm_acc_buffer.sv
../01_snax_llm_fp4_subsystem/o32_preload_rescaler.sv
../01_snax_llm_fp4_subsystem/log8llm_normalizer.sv
../01_snax_llm_fp4_subsystem/snax_sfu_fp20_units.sv
../01_snax_llm_fp4_subsystem/snax_llm_sfu_opt_pipe.sv
../01_snax_llm_fp4_subsystem/log8llm_core.sv
../01_snax_llm_fp4_subsystem/skid_buffer.sv
../01_snax_llm_fp4_subsystem/log8llm_stream_act.sv
../01_snax_llm_fp4_subsystem/log8llm_stream_wt_16ch.sv
../01_snax_llm_fp4_subsystem/log8llm_stream_write_out.sv
../01_snax_llm_fp4_subsystem/snax_stream_read_256b.sv
../01_snax_llm_fp4_subsystem/snax_transpose_buffer.sv
../01_snax_llm_fp4_subsystem/snax_transpose_ctrl.sv
../01_snax_llm_fp4_subsystem/log8llm_dma.sv
../01_snax_llm_fp4_subsystem/log8llm_tile_fsm.sv
../01_snax_llm_fp4_subsystem/fixed_priority_arb_n.sv
../01_snax_llm_fp4_subsystem/tcdm_interconnect_llm.sv
../01_snax_llm_fp4_subsystem/multi_bank_tcdm_72b.sv
../01_snax_llm_fp4_subsystem/log8llm_top.sv

../01_snax_llm_fp4_subsystem/tb_log8llm_full_layer.sv
