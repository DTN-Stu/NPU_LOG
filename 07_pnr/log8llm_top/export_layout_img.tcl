# =============================================================================
# Headless Xvnc Innovus 15.2 High-Res Clean Layout Screenshot for log8llm_top
# =============================================================================
restoreDesign out/05_final.enc.dat log8llm_top

# Maximize canvas by hiding side panels
catch {setWindowPreference toolbox off}
catch {setWindowPreference viewColor off}
catch {setWindowPreference world off}
catch {setWindowPreference properties off}
catch {setWindowPreference status off}

# Clean physical view: routed wires + power grid + solid dark-maroon SRAMs
setDrawView place
catch {setLayerPreference allM0 -isVisible 0}
catch {setLayerPreference allM1 -isVisible 1}
catch {setLayerPreference allM2 -isVisible 1}
catch {setLayerPreference allM3 -isVisible 1}
catch {setLayerPreference allM4 -isVisible 1}
catch {setLayerPreference allM5 -isVisible 1}
catch {setLayerPreference allM6 -isVisible 1}
catch {setLayerPreference allM7 -isVisible 1}
catch {setLayerPreference allM8 -isVisible 1}

# Hide clutter (IO arrows, DRC markers, pin shapes, block halos, guides)
foreach pref {pinObj term io ioPin pin flightLine cellBlkgObj routeBlkgObj blockHalo obs guide fence region violation marker} {
    catch {setLayerPreference $pref -isVisible 0}
}

# Solid dark maroon fill on SRAM macros (matching publication figure style)
catch {setLayerPreference macro -isVisible 1}
catch {setLayerPreference block -isVisible 1}
catch {setLayerPreference block -color {#780B00}}
catch {setLayerPreference block -stipple solid}

source highlight_blocks.tcl

# Fit full die cleanly and dump GIF
fit
redraw
after 2500
dumpToGIF out/layout_log8llm_clean.gif
puts "INFO: Exported out/layout_log8llm_clean.gif!"
exit
