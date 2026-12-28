package com.tankvex

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.viewinterop.AndroidView
import com.tankvex.ai.TankOnnxBrain
import com.tankvex.render.BattlefieldRenderer
import com.tankvex.render.BattlefieldSurfaceView
import com.tankvex.render.BrushTool
import com.tankvex.render.HudTelemetry
import com.tankvex.sim.NativeTankSim
import com.tankvex.ui.SandboxHud

class MainActivity : ComponentActivity() {
    private lateinit var sim: NativeTankSim
    private lateinit var onnxBrain: TankOnnxBrain
    private var glView: BattlefieldSurfaceView? = null
    private var mapSeed: Long = 2026L

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        sim = NativeTankSim(initialMapId = 3)
        sim.resetSized(seed = mapSeed, mapId = 3, mapSizeMm = 1_500_000, compMode = 4, nPerTeam = 20)
        onnxBrain = TankOnnxBrain(this)

        setContent {
            var telemetry by remember { mutableStateOf(HudTelemetry()) }
            var paused by remember { mutableStateOf(false) }
            var speed by remember { mutableFloatStateOf(1.0f) }
            var activeBrush by remember { mutableStateOf(BrushTool.PAN) }
            var brushRadiusMm by remember { mutableIntStateOf(35_000) }
            var nPerTeam by remember { mutableIntStateOf(20) }
            var mapSizeMm by remember { mutableIntStateOf(1_500_000) }
            var useOnnxAi by remember { mutableStateOf(onnxBrain.isLoaded) }

            val renderer = remember {
                BattlefieldRenderer(sim, onnxBrain) { snap ->
                    runOnUiThread { telemetry = snap }
                }
            }

            fun triggerReset(newSeed: Long, targetN: Int, targetMapSizeMm: Int) {
                mapSeed = newSeed
                glView?.queueEvent {
                    sim.resetSized(
                        seed = newSeed,
                        mapId = 3,
                        mapSizeMm = targetMapSizeMm,
                        compMode = 4,
                        nPerTeam = targetN,
                    )
                    renderer.requestFullTerrainReload(recenterCamera = true)
                }
            }

            Box(modifier = Modifier.fillMaxSize()) {
                AndroidView(
                    modifier = Modifier.fillMaxSize(),
                    factory = { ctx ->
                        BattlefieldSurfaceView(ctx, renderer).also { view ->
                            glView = view
                        }
                    },
                    update = { view ->
                        view.activeBrush = activeBrush
                        view.brushRadiusMm = brushRadiusMm
                        renderer.paused = paused
                        renderer.speedMultiplier = speed
                        renderer.useOnnxAi = useOnnxAi && onnxBrain.isLoaded
                    },
                )

                SandboxHud(
                    telemetry = telemetry,
                    paused = paused,
                    speed = speed,
                    activeBrush = activeBrush,
                    brushRadiusMm = brushRadiusMm,
                    nPerTeam = nPerTeam,
                    mapSizeMm = mapSizeMm,
                    onnxReady = onnxBrain.isLoaded,
                    useOnnxAi = useOnnxAi,
                    onTogglePause = { paused = !paused },
                    onSelectSpeed = { speed = it },
                    onSelectBrush = { activeBrush = it },
                    onBrushRadiusChange = { brushRadiusMm = it },
                    onResetProcedural = {
                        triggerReset(mapSeed + 1L, nPerTeam, mapSizeMm)
                    },
                    onSelectTeamSize = { nextN ->
                        if (nextN != nPerTeam) {
                            nPerTeam = nextN
                            triggerReset(mapSeed, nextN, mapSizeMm)
                        }
                    },
                    onSelectMapSize = { nextMm ->
                        if (nextMm != mapSizeMm) {
                            mapSizeMm = nextMm
                            triggerReset(mapSeed, nPerTeam, nextMm)
                        }
                    },
                    onToggleAiMode = {
                        if (onnxBrain.isLoaded) {
                            val next = !useOnnxAi
                            useOnnxAi = next
                            glView?.queueEvent {
                                onnxBrain.resetHidden()
                                renderer.useOnnxAi = next
                            }
                        }
                    },
                )
            }
        }
    }

    override fun onResume() {
        super.onResume()
        glView?.onResume()
    }

    override fun onPause() {
        glView?.onPause()
        super.onPause()
    }

    override fun onDestroy() {
        onnxBrain.close()
        sim.destroy()
        super.onDestroy()
    }
}
