package com.tankvex.render

import android.annotation.SuppressLint
import android.content.Context
import android.opengl.GLSurfaceView
import android.view.MotionEvent
import android.view.ScaleGestureDetector
import com.tankvex.sim.NativeTankSim

enum class BrushTool(val label: String, val cellFlag: Int, val isClear: Boolean) {
    PAN("Pan", 0, false),
    FOREST("Forest", NativeTankSim.CELL_FOREST, false),
    RIDGE("Ridge", NativeTankSim.CELL_RIDGE, false),
    OBSTACLE("Ruins", NativeTankSim.CELL_BLOCKER, false),
    COVER("Cover", NativeTankSim.CELL_COVER, false),
    ERASER("Clear", NativeTankSim.CELL_BLOCKER or NativeTankSim.CELL_COVER or NativeTankSim.CELL_FOREST or NativeTankSim.CELL_RIDGE, true),
}

@SuppressLint("ViewConstructor")
class BattlefieldSurfaceView(
    context: Context,
    val renderer: BattlefieldRenderer,
) : GLSurfaceView(context) {

    @Volatile var activeBrush: BrushTool = BrushTool.PAN
    @Volatile var brushRadiusMm: Int = 35_000

    private var lastTouchX = 0f
    private var lastTouchY = 0f
    private var isScaling = false

    private val scaleDetector = ScaleGestureDetector(
        context,
        object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
            override fun onScaleBegin(detector: ScaleGestureDetector): Boolean {
                isScaling = true
                return true
            }

            override fun onScale(detector: ScaleGestureDetector): Boolean {
                renderer.camZoom = (renderer.camZoom * detector.scaleFactor).coerceIn(0.65f, 14.0f)
                return true
            }

            override fun onScaleEnd(detector: ScaleGestureDetector) {
                isScaling = false
            }
        },
    )

    init {
        setEGLContextClientVersion(3)
        setRenderer(renderer)
        renderMode = RENDERMODE_CONTINUOUSLY
    }

    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(event: MotionEvent): Boolean {
        scaleDetector.onTouchEvent(event)
        if (event.pointerCount > 1 || isScaling) {
            return true
        }
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                lastTouchX = event.x
                lastTouchY = event.y
                if (activeBrush != BrushTool.PAN) {
                    applyBrushAt(event.x, event.y)
                }
            }
            MotionEvent.ACTION_MOVE -> {
                val dx = event.x - lastTouchX
                val dy = event.y - lastTouchY
                lastTouchX = event.x
                lastTouchY = event.y
                if (activeBrush == BrushTool.PAN) {
                    renderer.panByScreenDelta(dx, dy)
                } else {
                    applyBrushAt(event.x, event.y)
                }
            }
        }
        return true
    }

    private fun applyBrushAt(sx: Float, sy: Float) {
        val brush = activeBrush
        if (brush == BrushTool.PAN) return
        val (wx, wy) = renderer.screenToWorldMm(sx, sy)
        val r = brushRadiusMm
        queueEvent {
            renderer.sim.paintCircle(wx, wy, r, brush.cellFlag, brush.isClear)
            renderer.markTerrainDirtyCircle(wx, wy, r)
        }
    }
}
