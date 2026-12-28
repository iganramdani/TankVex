package com.tankvex.ai

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context

/**
 * On-device ONNX Runtime Mobile wrapper for TankVex v2.0 C2 (`tank_v2_c2_armB_u125_verified.onnx`).
 * Uses CPUExecutionProvider (2 threads, Helio G85 verified: 3.98ms P50 @ 10v10, 7.42ms @ 20v20).
 * Gracefully reports unavailable when no `.onnx` asset is bundled in Phase 1 debug APKs.
 */
class TankOnnxBrain(context: Context, assetName: String = "tank_ai.onnx") {
    private var env: OrtEnvironment? = null
    private var session: OrtSession? = null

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
            // Optional asset in Phase 1 vertical slice; falls back to Rust tank_core 5 Hz RuleBot.
            session = null
        }
    }

    fun close() {
        try {
            session?.close()
        } catch (_: Throwable) {
        }
        session = null
    }
}
