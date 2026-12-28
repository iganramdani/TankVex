package com.tankvex.render

import android.opengl.GLES30
import android.opengl.GLSurfaceView
import com.tankvex.ai.TankOnnxBrain
import com.tankvex.sim.NativeTankSim
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

data class HudTelemetry(
    val blueAlive: Int = 20,
    val redAlive: Int = 20,
    val matchSeconds: Int = 0,
    val fps: Int = 60,
    val winner: Int = 2,
    val done: Int = 0,
    val nnActive: Boolean = false,
)

/**
 * OpenGL ES 3.0 Zero-GC 16-bit Pixel-Art Battlefield Renderer (Phase 1.1).
 * - 60 FPS linear interpolation over 30 Hz Rust `tank_core` ticks (up to 50v50 = 100 tanks)
 * - Batched 5 Hz ONNX neural AI (`AI:NN`) with live toggle & seamless fallback to RuleBot (`AI:BOT`)
 * - Portrait-first camera framing + zoom-out minimum screen-pixel readability clamp
 * - Dynamic `GL_NEAREST` organic terrain texture (1.5km / 2.5km / 3.5km) with partial `glTexSubImage2D`
 * - Punchier combat VFX: glowing elongated AP tracer streaks, large multi-frame explosions,
 *   lingering damaged/burning smoke plumes, and persistent dark scorch craters.
 */
class BattlefieldRenderer(
    val sim: NativeTankSim,
    private val onnxBrain: TankOnnxBrain,
    private val onTelemetry: (HudTelemetry) -> Unit,
) : GLSurfaceView.Renderer {

    companion object {
        private const val TICK_DT = 1.0f / 30.0f
        private const val DECISION_INTERVAL = 6 // 5 Hz AI decisions over 30 Hz sim
        private const val MAX_QUADS = 2048
        private const val FLOATS_PER_VERTEX = 5 // x, y, u, v, alpha
        private const val VERTS_PER_QUAD = 6
        private const val MAX_TRACKS = 320
        private const val MAX_CRATERS = 128
        private const val MAX_VFX = 160

        private const val VERT_SHADER = """#version 300 es
            precision highp float;
            layout(location = 0) in vec2 aPos;
            layout(location = 1) in vec2 aUv;
            layout(location = 2) in float aAlpha;
            uniform vec2 uCamCenter;
            uniform vec2 uCamHalfSpan;
            out vec2 vUv;
            out float vAlpha;
            void main() {
                vec2 ndc = (aPos - uCamCenter) / uCamHalfSpan;
                gl_Position = vec4(ndc, 0.0, 1.0);
                vUv = aUv;
                vAlpha = aAlpha;
            }
        """

        private const val FRAG_SHADER = """#version 300 es
            precision mediump float;
            in vec2 vUv;
            in float vAlpha;
            uniform sampler2D uTex;
            out vec4 fragColor;
            void main() {
                vec4 c = texture(uTex, vUv);
                if (c.a * vAlpha < 0.02) discard;
                fragColor = vec4(c.rgb, c.a * vAlpha);
            }
        """
    }

    // Camera state (world mm)
    @Volatile var camX = 750_000f
    @Volatile var camY = 750_000f
    @Volatile var camZoom = 1.0f

    // Simulation & AI controls
    @Volatile var paused = false
    @Volatile var speedMultiplier = 1.0f
    @Volatile var useOnnxAi = onnxBrain.isLoaded

    private var viewW = 1080
    private var viewH = 2340
    private var programId = 0
    private var uCamCenter = 0
    private var uCamHalfSpan = 0
    private var uTex = 0
    private var atlasTexId = 0
    private var terrainBuilder: TerrainTextureBuilder? = null
    private var nnTicksUntilDecision = 0
    private var nnActuallyRunning = false

    // Pending terrain refresh flags
    @Volatile private var needFullTerrainUpload = true
    @Volatile private var dirtyMinGx = 0
    @Volatile private var dirtyMinGy = 0
    @Volatile private var dirtyMaxGx = -1
    @Volatile private var dirtyMaxGy = -1

    // Zero-GC quad batch buffer
    private val quadFloats = FloatArray(MAX_QUADS * VERTS_PER_QUAD * FLOATS_PER_VERTEX)
    private val quadBuf: FloatBuffer = ByteBuffer
        .allocateDirect(quadFloats.size * 4)
        .order(ByteOrder.nativeOrder())
        .asFloatBuffer()
    private var quadCount = 0

    // Per-tank visual animation state (Zero-GC, sized for 100 tanks)
    private val turretRecoil = FloatArray(NativeTankSim.MAX_TANKS)
    private val treadDist = FloatArray(NativeTankSim.MAX_TANKS)
    private val lastTrackX = FloatArray(NativeTankSim.MAX_TANKS)
    private val lastTrackY = FloatArray(NativeTankSim.MAX_TANKS)

    // Persistent track marks ring buffer
    private val trackX = FloatArray(MAX_TRACKS)
    private val trackY = FloatArray(MAX_TRACKS)
    private val trackAng = FloatArray(MAX_TRACKS)
    private val trackAlpha = FloatArray(MAX_TRACKS)
    private var trackHead = 0

    // Persistent scorch craters ring buffer
    private val craterX = FloatArray(MAX_CRATERS)
    private val craterY = FloatArray(MAX_CRATERS)
    private val craterSize = FloatArray(MAX_CRATERS)
    private var craterCount = 0
    private var craterHead = 0

    // Transient VFX pool: type 0=explosion, 1=muzzle, 2=sparks, 3=smoke
    private val vfxActive = BooleanArray(MAX_VFX)
    private val vfxType = IntArray(MAX_VFX)
    private val vfxX = FloatArray(MAX_VFX)
    private val vfxY = FloatArray(MAX_VFX)
    private val vfxAng = FloatArray(MAX_VFX)
    private val vfxAge = FloatArray(MAX_VFX)
    private val vfxLife = FloatArray(MAX_VFX)
    private val vfxSize = FloatArray(MAX_VFX)
    private var vfxHead = 0

    private var lastFrameNs = 0L
    private var simAccum = 0f
    private var fpsFrames = 0
    private var fpsAccumNs = 0L
    private var currentFps = 60
    private var hudReportAccum = 0f

    fun requestFullTerrainReload(recenterCamera: Boolean = true) {
        trackAlpha.fill(0f)
        craterCount = 0
        craterHead = 0
        vfxActive.fill(false)
        turretRecoil.fill(0f)
        treadDist.fill(0f)
        lastTrackX.fill(0f)
        lastTrackY.fill(0f)
        nnTicksUntilDecision = 0
        onnxBrain.resetHidden()
        if (recenterCamera) {
            camX = sim.mapWidthMm * 0.5f
            camY = sim.mapHeightMm * 0.5f
            camZoom = 1.0f
        }
        needFullTerrainUpload = true
    }

    fun markTerrainDirtyCircle(cxMm: Int, cyMm: Int, radiusMm: Int) {
        val cell = 5_000
        val gx0 = ((cxMm - radiusMm) / cell - 1).coerceIn(0, sim.gridW - 1)
        val gy0 = ((cyMm - radiusMm) / cell - 1).coerceIn(0, sim.gridH - 1)
        val gx1 = ((cxMm + radiusMm) / cell + 1).coerceIn(0, sim.gridW - 1)
        val gy1 = ((cyMm + radiusMm) / cell + 1).coerceIn(0, sim.gridH - 1)
        if (dirtyMaxGx < dirtyMinGx) {
            dirtyMinGx = gx0; dirtyMinGy = gy0; dirtyMaxGx = gx1; dirtyMaxGy = gy1
        } else {
            dirtyMinGx = minOf(dirtyMinGx, gx0)
            dirtyMinGy = minOf(dirtyMinGy, gy0)
            dirtyMaxGx = maxOf(dirtyMaxGx, gx1)
            dirtyMaxGy = maxOf(dirtyMaxGy, gy1)
        }
    }

    private fun computeCameraHalfSpan(): Pair<Float, Float> {
        val aspect = viewW.toFloat() / maxOf(1, viewH).toFloat()
        return if (aspect < 1.0f) {
            // Portrait orientation: fit full horizontal battlefield width cleanly at zoom 1.0
            val halfW = (sim.mapWidthMm * 0.52f) / camZoom
            val halfH = halfW / aspect
            halfW to halfH
        } else {
            val halfH = (sim.mapHeightMm * 0.52f) / camZoom
            val halfW = halfH * aspect
            halfW to halfH
        }
    }

    fun screenToWorldMm(sx: Float, sy: Float): Pair<Int, Int> {
        val (halfW, halfH) = computeCameraHalfSpan()
        val ndcX = (sx / maxOf(1, viewW)) * 2f - 1f
        val ndcY = 1f - (sy / maxOf(1, viewH)) * 2f
        val wx = (camX + ndcX * halfW).toInt().coerceIn(0, sim.mapWidthMm)
        val wy = (camY + ndcY * halfH).toInt().coerceIn(0, sim.mapHeightMm)
        return wx to wy
    }

    fun panByScreenDelta(dxPx: Float, dyPx: Float) {
        val (halfW, halfH) = computeCameraHalfSpan()
        val worldDx = -(dxPx / maxOf(1, viewW)) * 2f * halfW
        val worldDy = (dyPx / maxOf(1, viewH)) * 2f * halfH
        camX = (camX + worldDx).coerceIn(0f, sim.mapWidthMm.toFloat())
        camY = (camY + worldDy).coerceIn(0f, sim.mapHeightMm.toFloat())
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES30.glClearColor(0.11f, 0.14f, 0.12f, 1.0f)
        GLES30.glEnable(GLES30.GL_BLEND)
        GLES30.glBlendFunc(GLES30.GL_SRC_ALPHA, GLES30.GL_ONE_MINUS_SRC_ALPHA)

        programId = linkProgram(VERT_SHADER, FRAG_SHADER)
        uCamCenter = GLES30.glGetUniformLocation(programId, "uCamCenter")
        uCamHalfSpan = GLES30.glGetUniformLocation(programId, "uCamHalfSpan")
        uTex = GLES30.glGetUniformLocation(programId, "uTex")

        atlasTexId = PixelArtAtlas.createGlTexture()
        terrainBuilder?.release()
        terrainBuilder = TerrainTextureBuilder(sim.gridW, sim.gridH).also {
            it.initGlTexture(sim.mapCells)
        }
        camX = sim.mapWidthMm * 0.5f
        camY = sim.mapHeightMm * 0.5f
        needFullTerrainUpload = false
        lastFrameNs = System.nanoTime()
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        viewW = maxOf(1, width)
        viewH = maxOf(1, height)
        GLES30.glViewport(0, 0, viewW, viewH)
    }

    override fun onDrawFrame(gl: GL10?) {
        val nowNs = System.nanoTime()
        val dtNs = (nowNs - lastFrameNs).coerceIn(1_000_000L, 100_000_000L)
        lastFrameNs = nowNs
        val dt = dtNs * 1e-9f

        fpsFrames++
        fpsAccumNs += dtNs
        if (fpsAccumNs >= 500_000_000L) {
            currentFps = ((fpsFrames * 1_000_000_000L) / fpsAccumNs).toInt()
            fpsFrames = 0
            fpsAccumNs = 0L
        }

        // Upload terrain changes or rebuild texture if map size changed
        var tb = terrainBuilder
        if (needFullTerrainUpload) {
            if (tb == null || tb.gridW != sim.gridW || tb.gridH != sim.gridH) {
                tb?.release()
                tb = TerrainTextureBuilder(sim.gridW, sim.gridH)
                terrainBuilder = tb
            }
            tb.initGlTexture(sim.mapCells)
            needFullTerrainUpload = false
            dirtyMaxGx = -1
        } else if (tb != null && dirtyMaxGx >= dirtyMinGx) {
            tb.updateSubRegion(sim.mapCells, dirtyMinGx, dirtyMinGy, dirtyMaxGx, dirtyMaxGy)
            dirtyMaxGx = -1
        }

        // Fixed 30 Hz simulation accumulator
        if (!paused) {
            simAccum += dt * speedMultiplier
            var stepsToRun = (simAccum / TICK_DT).toInt()
            if (stepsToRun > 0) {
                stepsToRun = stepsToRun.coerceAtMost(10)
                simAccum -= stepsToRun * TICK_DT
                stepSimulation(stepsToRun)
                consumeSimEventsAndEffects(stepsToRun)
            }
        }
        updateAnimations(dt)

        val interpAlpha = if (paused) 1.0f else (simAccum / TICK_DT).coerceIn(0f, 1f)

        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT)
        GLES30.glUseProgram(programId)
        val (halfW, halfH) = computeCameraHalfSpan()
        val mmPerPx = (2f * halfW) / maxOf(1, viewW).toFloat()
        GLES30.glUniform2f(uCamCenter, camX, camY)
        GLES30.glUniform2f(uCamHalfSpan, halfW, halfH)
        GLES30.glUniform1i(uTex, 0)

        // Pass 1: 16-bit Multi-Tone Organic Terrain Texture
        if (tb != null && tb.textureId != 0) {
            quadCount = 0
            pushQuad(
                sim.mapWidthMm * 0.5f,
                sim.mapHeightMm * 0.5f,
                sim.mapWidthMm.toFloat(),
                sim.mapHeightMm.toFloat(),
                0f,
                0f, 0f, 1f, 1f,
                1f,
            )
            flushQuads(tb.textureId)
        }

        // Pass 2: Sprite Atlas (Tracks -> Craters -> Wrecks -> Shadows -> Hulls -> Turrets -> Tracers -> VFX)
        quadCount = 0
        drawTrackMarks()
        drawCraters()
        drawTanks(interpAlpha, mmPerPx)
        drawProjectiles(mmPerPx)
        drawVfx(mmPerPx)
        flushQuads(atlasTexId)

        hudReportAccum += dt
        if (hudReportAccum >= 0.20f) {
            hudReportAccum = 0f
            onTelemetry(
                HudTelemetry(
                    blueAlive = sim.counts[4],
                    redAlive = sim.counts[5],
                    matchSeconds = sim.counts[3] / 30,
                    fps = currentFps,
                    winner = sim.counts[7],
                    done = sim.counts[6],
                    nnActive = nnActuallyRunning,
                )
            )
        }
    }

    private fun stepSimulation(stepsToRun: Int) {
        if (useOnnxAi && onnxBrain.isLoaded && sim.counts[6] == 0) {
            var remaining = stepsToRun
            var ok = true
            while (remaining > 0 && ok) {
                if (nnTicksUntilDecision <= 0) {
                    val active = sim.fillActorObs()
                    ok = active > 0 && onnxBrain.inferBatch(sim, active)
                    nnTicksUntilDecision = DECISION_INTERVAL
                }
                if (ok) {
                    val chunk = minOf(remaining, nnTicksUntilDecision)
                    sim.stepTicksWithActions(sim.nnActions, chunk)
                    nnTicksUntilDecision -= chunk
                    remaining -= chunk
                }
            }
            if (ok) {
                nnActuallyRunning = true
                return
            }
            // Fallback to Rust RuleBot if ONNX fails mid-run
            nnActuallyRunning = false
            if (remaining > 0) {
                sim.stepTicks(remaining, personalityMode = 0)
            }
        } else {
            nnActuallyRunning = false
            sim.stepTicks(stepsToRun, personalityMode = 0)
        }
    }

    private fun consumeSimEventsAndEffects(stepsRan: Int) {
        val active = sim.counts[0].coerceIn(0, NativeTankSim.MAX_TANKS)
        val tick = sim.counts[3]
        for (i in 0 until active) {
            val base = i * NativeTankSim.TANK_STRIDE
            val x = sim.tankData[base]
            val y = sim.tankData[base + 1]
            val hull = sim.tankData[base + 2]
            val turret = sim.tankData[base + 3]
            val alive = sim.tankData[base + 5] > 0.5f
            val disabled = sim.tankData[base + 6] > 0.5f
            val speed = abs(sim.tankData[base + 8])
            val fired = sim.tankData[base + 9] > 0.5f
            val burning = sim.tankData[base + 10] > 0.5f
            val hp = sim.tankData[base + 11]

            if (alive) {
                treadDist[i] += speed * (stepsRan * TICK_DT)
                val dx = x - lastTrackX[i]
                val dy = y - lastTrackY[i]
                if (speed > 800f && (dx * dx + dy * dy) > 9_000f * 9_000f) {
                    trackX[trackHead] = x
                    trackY[trackHead] = y
                    trackAng[trackHead] = hull
                    trackAlpha[trackHead] = 0.72f
                    trackHead = (trackHead + 1) % MAX_TRACKS
                    lastTrackX[i] = x
                    lastTrackY[i] = y
                }
                if (fired) {
                    turretRecoil[i] = 1.0f
                    val muzzleDist = 12_000f
                    spawnVfx(
                        type = 1,
                        x = x + cos(turret) * muzzleDist,
                        y = y + sin(turret) * muzzleDist,
                        ang = turret,
                        life = 0.24f,
                        size = 22_000f,
                    )
                }
                // Lingering smoke plumes on burning, disabled, or heavily damaged tanks
                if (burning && ((tick + i) % 5 == 0)) {
                    spawnVfx(type = 3, x = x, y = y, ang = 0f, life = 1.15f, size = 20_000f)
                } else if ((disabled || hp <= 2.1f) && ((tick + i * 3) % 14 == 0)) {
                    spawnVfx(type = 3, x = x, y = y, ang = 0f, life = 0.95f, size = 16_000f)
                }
            }
        }

        val evCount = sim.counts[2].coerceIn(0, NativeTankSim.MAX_EVENTS)
        for (e in 0 until evCount) {
            val eb = e * NativeTankSim.EVENT_STRIDE
            val kind = sim.eventData[eb].toInt()
            val ex = sim.eventData[eb + 1]
            val ey = sim.eventData[eb + 2]
            when (kind) {
                NativeTankSim.EV_DESTROYED, NativeTankSim.EV_AMMO_RACK, NativeTankSim.EV_FIRE_BURNOUT -> {
                    // Punchy dual-layer explosion + lingering smoke + dark scorch crater
                    spawnVfx(type = 0, x = ex, y = ey, ang = 0f, life = 0.62f, size = 46_000f)
                    spawnVfx(type = 0, x = ex + 5_000f, y = ey + 4_000f, ang = 0.8f, life = 0.45f, size = 30_000f)
                    spawnVfx(type = 3, x = ex, y = ey + 3_000f, ang = 0f, life = 1.35f, size = 26_000f)
                    craterX[craterHead] = ex
                    craterY[craterHead] = ey
                    craterSize[craterHead] = 30_000f
                    craterHead = (craterHead + 1) % MAX_CRATERS
                    if (craterCount < MAX_CRATERS) craterCount++
                }
                NativeTankSim.EV_PENETRATION, NativeTankSim.EV_FLANK_HIT -> {
                    spawnVfx(type = 0, x = ex, y = ey, ang = 0f, life = 0.34f, size = 26_000f)
                }
                NativeTankSim.EV_RICOCHET, NativeTankSim.EV_NON_PEN -> {
                    spawnVfx(type = 2, x = ex, y = ey, ang = (e * 1.3f), life = 0.26f, size = 22_000f)
                }
            }
        }
    }

    private fun updateAnimations(dt: Float) {
        for (i in 0 until NativeTankSim.MAX_TANKS) {
            if (turretRecoil[i] > 0f) {
                turretRecoil[i] = (turretRecoil[i] - dt * 5.5f).coerceAtLeast(0f)
            }
        }
        for (i in 0 until MAX_TRACKS) {
            if (trackAlpha[i] > 0f) {
                trackAlpha[i] = (trackAlpha[i] - dt * 0.032f).coerceAtLeast(0f)
            }
        }
        for (i in 0 until MAX_VFX) {
            if (vfxActive[i]) {
                vfxAge[i] += dt
                if (vfxType[i] == 3) {
                    vfxY[i] += dt * 5_500f // smoke rises gently
                }
                if (vfxAge[i] >= vfxLife[i]) {
                    vfxActive[i] = false
                }
            }
        }
    }

    private fun spawnVfx(type: Int, x: Float, y: Float, ang: Float, life: Float, size: Float) {
        val idx = vfxHead
        vfxHead = (vfxHead + 1) % MAX_VFX
        vfxActive[idx] = true
        vfxType[idx] = type
        vfxX[idx] = x
        vfxY[idx] = y
        vfxAng[idx] = ang
        vfxAge[idx] = 0f
        vfxLife[idx] = life
        vfxSize[idx] = size
    }

    private fun drawTrackMarks() {
        for (i in 0 until MAX_TRACKS) {
            val a = trackAlpha[i]
            if (a > 0.03f) {
                pushAtlasTile(trackX[i], trackY[i], 14_500f, trackAng[i], col = 7, row = 4, alpha = a)
            }
        }
    }

    private fun drawCraters() {
        for (i in 0 until craterCount) {
            pushAtlasTile(craterX[i], craterY[i], craterSize[i], 0f, col = 7, row = 0, alpha = 0.90f)
        }
    }

    private fun drawTanks(alpha: Float, mmPerPx: Float) {
        val active = sim.counts[0].coerceIn(0, NativeTankSim.MAX_TANKS)
        // Minimum screen-pixel readability clamp when zoomed far out on 2.5km-3.5km maps
        val minReadableWorld = mmPerPx * 22f

        // First draw blackened wrecks underneath living units
        for (i in 0 until active) {
            val b = i * NativeTankSim.TANK_STRIDE
            if (sim.tankData[b + 5] > 0.5f) continue
            val team = sim.tankData[b + 4].toInt().coerceIn(0, 1)
            val cls = sim.tankData[b + 7].toInt().coerceIn(0, 3)
            val size = max(tankVisualSize(cls), minReadableWorld * 0.85f)
            pushAtlasTile(sim.tankData[b], sim.tankData[b + 1], size, sim.tankData[b + 2], 3, team * 4 + cls, 0.95f)
        }

        // Next draw living tanks in 3 layers: Shadow -> Animated Hull -> Recoiling Turret
        for (i in 0 until active) {
            val b = i * NativeTankSim.TANK_STRIDE
            if (sim.tankData[b + 5] <= 0.5f) continue
            val x = lerp(sim.prevTankData[b], sim.tankData[b], alpha)
            val y = lerp(sim.prevTankData[b + 1], sim.tankData[b + 1], alpha)
            val hull = lerpAngle(sim.prevTankData[b + 2], sim.tankData[b + 2], alpha)
            val turret = lerpAngle(sim.prevTankData[b + 3], sim.tankData[b + 3], alpha)
            val team = sim.tankData[b + 4].toInt().coerceIn(0, 1)
            val cls = sim.tankData[b + 7].toInt().coerceIn(0, 3)
            val row = team * 4 + cls
            val baseSize = tankVisualSize(cls)
            val size = max(baseSize, minReadableWorld)
            val scaleRatio = size / baseSize

            // Layer 1: Pixel drop shadow offset bottom-right (gives crisp contrast when zoomed out)
            val shadowOff = 2_200f * scaleRatio
            pushAtlasTile(x + shadowOff, y - shadowOff, size * 1.08f, hull, col = 4, row = cls, alpha = 0.90f)
            // Layer 2: Hull with tread-scroll phase
            val treadCol = ((treadDist[i] / 2_400f).toInt() and 1)
            pushAtlasTile(x, y, size, hull, col = treadCol, row = row, alpha = 1.0f)
            // Layer 3: Independent turret with backward recoil kick
            val recoilOffset = turretRecoil[i] * 3_200f * scaleRatio
            val tx = x - cos(turret) * recoilOffset
            val ty = y - sin(turret) * recoilOffset
            pushAtlasTile(tx, ty, size, turret, col = 2, row = row, alpha = 1.0f)
        }
    }

    private fun drawProjectiles(mmPerPx: Float) {
        val pCnt = sim.counts[1].coerceIn(0, NativeTankSim.MAX_PROJECTILES)
        val tracerLen = max(26_000f, mmPerPx * 26f)
        val tracerThick = max(14_000f, mmPerPx * 13f)
        val trailOffset = tracerLen * 0.42f
        for (i in 0 until pCnt) {
            val b = i * NativeTankSim.PROJ_STRIDE
            val px = sim.projData[b]
            val py = sim.projData[b + 1]
            val ang = sim.projData[b + 2]
            // Trailing luminous streak behind the AP shell
            pushAtlasTileRect(
                px - cos(ang) * trailOffset,
                py - sin(ang) * trailOffset,
                tracerLen * 1.15f,
                tracerThick * 0.72f,
                ang,
                col = 7,
                row = 3,
                alpha = 0.58f,
            )
            // Bright foreground AP shell core
            pushAtlasTileRect(
                px,
                py,
                tracerLen,
                tracerThick,
                ang,
                col = 7,
                row = 3,
                alpha = 1.0f,
            )
        }
    }

    private fun drawVfx(mmPerPx: Float) {
        val minVfx = mmPerPx * 18f
        for (i in 0 until MAX_VFX) {
            if (!vfxActive[i]) continue
            val t = (vfxAge[i] / vfxLife[i]).coerceIn(0f, 0.999f)
            val sz = max(vfxSize[i], minVfx)
            when (vfxType[i]) {
                0 -> { // 4-frame pixel explosion
                    val frame = (t * 4f).toInt().coerceIn(0, 3)
                    pushAtlasTile(vfxX[i], vfxY[i], sz * (0.9f + 0.35f * t), vfxAng[i], col = 6, row = frame, alpha = 1f - t * 0.25f)
                }
                1 -> { // 3-frame pixel muzzle flash
                    val frame = (t * 3f).toInt().coerceIn(0, 2)
                    pushAtlasTile(vfxX[i], vfxY[i], sz, vfxAng[i], col = 5, row = frame, alpha = 1f - t * 0.35f)
                }
                2 -> { // Ricochet spark burst
                    pushAtlasTile(vfxX[i], vfxY[i], sz, vfxAng[i], col = 7, row = 1, alpha = 1f - t)
                }
                else -> { // Rising lingering smoke plume
                    pushAtlasTile(vfxX[i], vfxY[i], sz * (0.85f + 0.75f * t), 0f, col = 7, row = 2, alpha = (1f - t) * 0.80f)
                }
            }
        }
    }

    private fun tankVisualSize(cls: Int): Float = when (cls) {
        0 -> 19_000f // Light
        1 -> 22_000f // Medium
        2 -> 25_000f // Heavy
        else -> 22_500f // TD / Artillery
    }

    private fun pushAtlasTile(cx: Float, cy: Float, size: Float, angleRad: Float, col: Int, row: Int, alpha: Float) {
        pushAtlasTileRect(cx, cy, size, size, angleRad, col, row, alpha)
    }

    private fun pushAtlasTileRect(
        cx: Float,
        cy: Float,
        w: Float,
        h: Float,
        angleRad: Float,
        col: Int,
        row: Int,
        alpha: Float,
    ) {
        val du = 1.0f / PixelArtAtlas.COLS
        val dv = 1.0f / PixelArtAtlas.ROWS
        val u0 = col * du
        val v0 = row * dv
        pushQuad(cx, cy, w, h, angleRad, u0, v0, u0 + du, v0 + dv, alpha)
    }

    private fun pushQuad(
        cx: Float,
        cy: Float,
        w: Float,
        h: Float,
        angleRad: Float,
        u0: Float,
        v0: Float,
        u1: Float,
        v1: Float,
        alpha: Float,
    ) {
        if (quadCount >= MAX_QUADS) return
        val hw = w * 0.5f
        val hh = h * 0.5f
        val c = cos(angleRad)
        val s = sin(angleRad)

        val x0 = cx + (-hw * c - (-hh) * s)
        val y0 = cy + (-hw * s + (-hh) * c)
        val x1 = cx + (hw * c - (-hh) * s)
        val y1 = cy + (hw * s + (-hh) * c)
        val x2 = cx + (hw * c - hh * s)
        val y2 = cy + (hw * s + hh * c)
        val x3 = cx + (-hw * c - hh * s)
        val y3 = cy + (-hw * s + hh * c)

        var idx = quadCount * VERTS_PER_QUAD * FLOATS_PER_VERTEX
        quadFloats[idx++] = x0; quadFloats[idx++] = y0; quadFloats[idx++] = u0; quadFloats[idx++] = v0; quadFloats[idx++] = alpha
        quadFloats[idx++] = x1; quadFloats[idx++] = y1; quadFloats[idx++] = u1; quadFloats[idx++] = v0; quadFloats[idx++] = alpha
        quadFloats[idx++] = x2; quadFloats[idx++] = y2; quadFloats[idx++] = u1; quadFloats[idx++] = v1; quadFloats[idx++] = alpha
        quadFloats[idx++] = x0; quadFloats[idx++] = y0; quadFloats[idx++] = u0; quadFloats[idx++] = v0; quadFloats[idx++] = alpha
        quadFloats[idx++] = x2; quadFloats[idx++] = y2; quadFloats[idx++] = u1; quadFloats[idx++] = v1; quadFloats[idx++] = alpha
        quadFloats[idx++] = x3; quadFloats[idx++] = y3; quadFloats[idx++] = u0; quadFloats[idx++] = v1; quadFloats[idx] = alpha
        quadCount++
    }

    private fun flushQuads(texId: Int) {
        if (quadCount == 0) return
        val totalFloats = quadCount * VERTS_PER_QUAD * FLOATS_PER_VERTEX
        quadBuf.clear()
        quadBuf.put(quadFloats, 0, totalFloats)
        quadBuf.position(0)

        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texId)

        val stride = FLOATS_PER_VERTEX * 4
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glEnableVertexAttribArray(1)
        GLES30.glEnableVertexAttribArray(2)

        quadBuf.position(0)
        GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, stride, quadBuf)
        quadBuf.position(2)
        GLES30.glVertexAttribPointer(1, 2, GLES30.GL_FLOAT, false, stride, quadBuf)
        quadBuf.position(4)
        GLES30.glVertexAttribPointer(2, 1, GLES30.GL_FLOAT, false, stride, quadBuf)

        GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, quadCount * VERTS_PER_QUAD)

        GLES30.glDisableVertexAttribArray(0)
        GLES30.glDisableVertexAttribArray(1)
        GLES30.glDisableVertexAttribArray(2)
        quadCount = 0
    }

    private fun lerp(a: Float, b: Float, t: Float): Float = a + (b - a) * t

    private fun lerpAngle(a: Float, b: Float, t: Float): Float {
        var diff = b - a
        val piF = PI.toFloat()
        while (diff > piF) diff -= 2f * piF
        while (diff < -piF) diff += 2f * piF
        return a + diff * t
    }

    private fun compileShader(type: Int, src: String): Int {
        val id = GLES30.glCreateShader(type)
        GLES30.glShaderSource(id, src)
        GLES30.glCompileShader(id)
        return id
    }

    private fun linkProgram(vs: String, fs: String): Int {
        val v = compileShader(GLES30.GL_VERTEX_SHADER, vs)
        val f = compileShader(GLES30.GL_FRAGMENT_SHADER, fs)
        val p = GLES30.glCreateProgram()
        GLES30.glAttachShader(p, v)
        GLES30.glAttachShader(p, f)
        GLES30.glLinkProgram(p)
        GLES30.glDeleteShader(v)
        GLES30.glDeleteShader(f)
        return p
    }
}
