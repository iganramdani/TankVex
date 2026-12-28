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
        sim.reset(seed = mapSeed, mapId = 3, compMode = 0, nPerTeam = 20)
        onnxBrain = TankOnnxBrain(this)

        setContent {
            var telemetry by remember { mutableStateOf(HudTelemetry()) }
            var paused by remember { mutableStateOf(false) }
            var speed by remember { mutableFloatStateOf(1.0f) }
            var activeBrush by remember { mutableStateOf(BrushTool.PAN) }
            var brushRadiusMm by remember { mutableIntStateOf(35_000) }
            var nPerTeam by remember { mutableIntStateOf(20) }

            val renderer = remember {
                BattlefieldRenderer(sim) { snap ->
                    runOnUiThread { telemetry = snap }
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
                    },
                )

                SandboxHud(
                    telemetry = telemetry,
                    paused = paused,
                    speed = speed,
                    activeBrush = activeBrush,
                    brushRadiusMm = brushRadiusMm,
                    nPerTeam = nPerTeam,
                    onnxReady = onnxBrain.isLoaded,
                    onTogglePause = { paused = !paused },
                    onSelectSpeed = { speed = it },
                    onSelectBrush = { activeBrush = it },
                    onBrushRadiusChange = { brushRadiusMm = it },
                    onResetProcedural = {
                        mapSeed += 1L
                        val targetN = nPerTeam
                        glView?.queueEvent {
                            sim.reset(seed = mapSeed, mapId = 3, compMode = 0, nPerTeam = targetN)
                            renderer.requestFullTerrainReload()
                        }
                    },
                    onToggleTeamSize = {
                        val nextN = if (nPerTeam == 20) 10 else 20
                        nPerTeam = nextN
                        glView?.queueEvent {
                            sim.reset(seed = mapSeed, mapId = 3, compMode = 0, nPerTeam = nextN)
                            renderer.requestFullTerrainReload()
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
