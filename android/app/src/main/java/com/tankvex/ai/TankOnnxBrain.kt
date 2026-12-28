package com.tankvex.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import com.tankvex.sim.NativeTankSim
import java.nio.FloatBuffer

/**
 * On-device ONNX Runtime Mobile actor for TankVex v2.0 C2 (`tank_v2_c2_armB_u125_verified.onnx`).
 * Uses CPUExecutionProvider (2 threads) with dynamic batch size `1..100` (up to 50v50),
 * persistent GRU hidden state (`[B, 256]`), and masked argmax decoding at 5 Hz.
 * Gracefully reports unavailable when no `.onnx` asset is bundled.
 */
class TankOnnxBrain(context: Context, assetName: String = "tank_ai.onnx") {
    companion object {
        const val HIDDEN_DIM = 256
    }

    private var env: OrtEnvironment? = null
    private var session: OrtSession? = null
    private val hiddenState = FloatArray(NativeTankSim.MAX_TANKS * HIDDEN_DIM)

    val isLoaded: Boolean
        get() = session != null

    init {
        try {
            val bytes = context.assets.open(assetName).use { it.readBytes() }
            val ortEnv = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(2)
                setInterOpNumThreads(1)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            env = ortEnv
            session = ortEnv.createSession(bytes, opts)
        } catch (_: Throwable) {
            session = null
        }
    }

    fun resetHidden() {
        hiddenState.fill(0f)
    }

    /**
     * Runs one batched 5 Hz forward pass over `active` tanks from `sim.obs*` buffers,
     * updates GRU `hiddenState`, and writes masked discrete actions into `sim.nnActions`.
     * Returns `true` on success, or `false` if ONNX is unavailable (caller falls back to RuleBot).
     */
    fun inferBatch(sim: NativeTankSim, active: Int): Boolean {
        val ortEnv = env ?: return false
        val ortSession = session ?: return false
        if (active <= 0 || active > NativeTankSim.MAX_TANKS) return false

        val b = active.toLong()
        var tSelf: OnnxTensor? = null
        var tTerrain: OnnxTensor? = null
        var tAlly: OnnxTensor? = null
        var tAllyMask: OnnxTensor? = null
        var tEnemy: OnnxTensor? = null
        var tEnemyMask: OnnxTensor? = null
        var tGlobal: OnnxTensor? = null
        var tHidden: OnnxTensor? = null
        var result: OrtSession.Result? = null

        return try {
            tSelf = OnnxTensor.createTensor(
                ortEnv,
                FloatBuffer.wrap(sim.obsSelf, 0, active * NativeTankSim.SELF_DIM),
                longArrayOf(b, NativeTankSim.SELF_DIM.toLong()),
            )
            tTerrain = OnnxTensor.createTensor(
                ortEnv,
                FloatBuffer.wrap(sim.obsTerrain, 0, active * NativeTankSim.TERRAIN_DIM),
                longArrayOf(b, NativeTankSim.TERRAIN_DIM.toLong()),
            )
            tAlly = OnnxTensor.createTensor(
                ortEnv,
                FloatBuffer.wrap(
                    sim.obsAlly,
                    0,
                    active * NativeTankSim.MAX_ALLY_SLOTS * NativeTankSim.ALLY_TOKEN_DIM,
                ),
                longArrayOf(b, NativeTankSim.MAX_ALLY_SLOTS.toLong(), NativeTankSim.ALLY_TOKEN_DIM.toLong()),
            )
            tAllyMask = OnnxTensor.createTensor(
                ortEnv,
                FloatBuffer.wrap(sim.obsAllyMask, 0, active * NativeTankSim.MAX_ALLY_SLOTS),
                longArrayOf(b, NativeTankSim.MAX_ALLY_SLOTS.toLong()),
            )
            tEnemy = OnnxTensor.createTensor(
                ortEnv,
                FloatBuffer.wrap(
                    sim.obsEnemy,
                    0,
                    active * NativeTankSim.MAX_ENEMY_SLOTS * NativeTankSim.ENEMY_TOKEN_DIM,
                ),
                longArrayOf(b, NativeTankSim.MAX_ENEMY_SLOTS.toLong(), NativeTankSim.ENEMY_TOKEN_DIM.toLong()),
            )
            tEnemyMask = OnnxTensor.createTensor(
                ortEnv,
                FloatBuffer.wrap(sim.obsEnemyMask, 0, active * NativeTankSim.MAX_ENEMY_SLOTS),
                longArrayOf(b, NativeTankSim.MAX_ENEMY_SLOTS.toLong()),
            )
            tGlobal = OnnxTensor.createTensor(
                ortEnv,
                FloatBuffer.wrap(sim.obsGlobal, 0, active * NativeTankSim.GLOBAL_DIM),
                longArrayOf(b, NativeTankSim.GLOBAL_DIM.toLong()),
            )
            tHidden = OnnxTensor.createTensor(
                ortEnv,
                FloatBuffer.wrap(hiddenState, 0, active * HIDDEN_DIM),
                longArrayOf(b, HIDDEN_DIM.toLong()),
            )

            val inputs = mapOf(
                "self_vec" to tSelf,
                "terrain" to tTerrain,
                "ally_tokens" to tAlly,
                "ally_mask" to tAllyMask,
                "enemy_tokens" to tEnemy,
                "enemy_mask" to tEnemyMask,
                "global_vec" to tGlobal,
                "h_in" to tHidden,
            )

            result = ortSession.run(inputs)

            val moveBuf = (result.get(0) as OnnxTensor).floatBuffer
            val speedBuf = (result.get(1) as OnnxTensor).floatBuffer
            val targetBuf = (result.get(2) as OnnxTensor).floatBuffer
            val fireBuf = (result.get(3) as OnnxTensor).floatBuffer
            val hOutBuf = (result.get(4) as OnnxTensor).floatBuffer

            hOutBuf.get(hiddenState, 0, active * HIDDEN_DIM)

            val masks = sim.actionMasks
            val outActions = sim.nnActions
            for (i in 0 until active) {
                val mBase = i * NativeTankSim.ACTION_MASK_DIM
                val aBase = i * NativeTankSim.ACTION_DIM
                outActions[aBase] = maskedArgmax(moveBuf, i * 9, 9, masks, mBase, 8).toByte()
                outActions[aBase + 1] = maskedArgmax(speedBuf, i * 3, 3, masks, mBase + 9, 0).toByte()
                outActions[aBase + 2] = maskedArgmax(targetBuf, i * 12, 12, masks, mBase + 12, 11).toByte()
                outActions[aBase + 3] = maskedArgmax(fireBuf, i * 2, 2, masks, mBase + 24, 0).toByte()
            }
            true
        } catch (_: Throwable) {
            false
        } finally {
            try { result?.close() } catch (_: Throwable) {}
            try { tSelf?.close() } catch (_: Throwable) {}
            try { tTerrain?.close() } catch (_: Throwable) {}
            try { tAlly?.close() } catch (_: Throwable) {}
            try { tAllyMask?.close() } catch (_: Throwable) {}
            try { tEnemy?.close() } catch (_: Throwable) {}
            try { tEnemyMask?.close() } catch (_: Throwable) {}
            try { tGlobal?.close() } catch (_: Throwable) {}
            try { tHidden?.close() } catch (_: Throwable) {}
        }
    }

    private fun maskedArgmax(
        logits: FloatBuffer,
        logitOffset: Int,
        count: Int,
        masks: ByteArray,
        maskOffset: Int,
        fallback: Int,
    ): Int {
        var bestIdx = fallback
        var bestVal = Float.NEGATIVE_INFINITY
        for (k in 0 until count) {
            if (masks[maskOffset + k].toInt() != 0) {
                val v = logits.get(logitOffset + k)
                if (v > bestVal) {
                    bestVal = v
                    bestIdx = k
                }
            }
        }
        return bestIdx
    }

    fun close() {
        try {
            session?.close()
        } catch (_: Throwable) {
        }
        session = null
    }
}
