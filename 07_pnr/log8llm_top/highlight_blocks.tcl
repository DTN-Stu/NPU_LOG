# =============================================================================
# Highlight all System Blocks of log8llm_top in Innovus 15.2
# Usage in Innovus: source highlight_blocks.tcl
# (All 11 major architectural groups on out/05_final.enc.dat)
# =============================================================================
dehighlight
deselectAll

# 1. 288-KB TCDM (32-Bank SRAM) -> solid Dark Maroon (no crosshatch highlight!)
# (Macros are rendered cleanly in solid maroon via setLayerPreference macro/block)

# 2. Byte-Ring DMA Engine (64B) -> index 2 (Royal Blue)
selectInst u_dma/*
highlight -index 2
deselectAll

# 3. Interleaved TCDM Crossbar -> index 3 (Forest Green)
selectInst u_interconnect/*
highlight -index 3
deselectAll

# 4. Data Streamers (Wt / Act / Read256 / Write-Out) -> index 4 (Yellow)
selectInst u_wt_streamer/*
selectInst u_act_streamer/*
selectInst u_read_256b/*
selectInst u_write_out/*
highlight -index 4
deselectAll

# 5. Tile Sequencer FSM -> index 5 (Magenta)
selectInst u_tile_fsm/*
highlight -index 5
deselectAll

# 6. Log8-FP4 MAC Array, D-Latch & O32 Preload -> index 6 (Cyan)
selectInst u_core/u_mac_array/*
selectInst u_core/u_acc_buffer/*
selectInst u_core/u_o32_preload/*
highlight -index 6
deselectAll

# 7. FlashAttention Softmax & l-Accum -> index 7 (Light Pink / Salmon)
selectInst u_core/u_exp_free_softmax/*
selectInst u_core/u_l_accum/*
highlight -index 7
deselectAll

# 8. Lazy FP16 Drain Normalizer -> index 8 (Purple)
selectInst u_core/u_normalizer/*
highlight -index 8
deselectAll

# 9. Custom-FP20 SFU & Fused FIFO -> index 9 (Dark Teal)
selectInst u_sfu/*
selectInst u_sfu_fused_fifo/*
highlight -index 9
deselectAll

# 10. Log-Quantizer (SLQ) -> index 10 (Gold / Brown)
selectInst u_slq_encoder/*
highlight -index 10
deselectAll

# 11. 16x16 V-Transpose Buffer -> index 11 (Lavender)
selectInst u_v_transpose/*
selectInst u_v_trans_ctrl/*
highlight -index 11
deselectAll

puts "INFO: Highlighted all 11 log8llm_top architectural block groups!"
