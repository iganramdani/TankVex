package com.tankvex.sim

/**
 * Zero-GC JNI bridge to Rust `libtank_ffi.so` (Single Source of Simulation Truth: `tank_core`).
 * All hot-path buffers are preallocated once and reused every frame.
 */
class NativeTankSim(initialMapId: Int = 3) {

    companion object {
        init {
            System.loadLibrary("tank_ffi")
        }

        const val MAX_TANKS = 40
        const val MAX_PROJECTILES = 128
        const val MAX_EVENTS = 32

        const val TANK_STRIDE = 12
        const val PROJ_STRIDE = 5
        const val EVENT_STRIDE = 4

        const val CELL_BLOCKER = 1
        const val CELL_COVER = 2
        const val CELL_FOREST = 4
        const val CELL_RIDGE = 8

        // EventKind codes matching crates/tank_core/src/event.rs
        const val EV_RICOCHET = 3
        const val EV_NON_PEN = 4
        const val EV_PENETRATION = 5
        const val EV_FLANK_HIT = 6
        const val EV_DESTROYED = 8
        const val EV_CREW_KO = 10
        const val EV_AMMO_RACK = 11
        const val EV_FIRE_START = 12
        const val EV_FIRE_BURNOUT = 13

        @JvmStatic
        private external fun nativeCreate(mapId: Int): Long

        @JvmStatic
        private external fun nativeDestroy(handle: Long)

        @JvmStatic
        private external fun nativeReset(
            handle: Long,
            seed: Long,
            mapId: Int,
            compMode: Int,
            nPerTeam: Int,
        ): Int

        @JvmStatic
        private external fun nativeGetMapDims(handle: Long, outDims: IntArray): Int

        @JvmStatic
        private external fun nativeCopyMapCells(handle: Long, outCells: ByteArray): Int

        @JvmStatic
        private external fun nativePaintCircle(
            handle: Long,
            cxMm: Int,
            cyMm: Int,
            radiusMm: Int,
            flag: Int,
            clear: Boolean,
        ): Int

        @JvmStatic
        private external fun nativeStepSandbox(
            handle: Long,
            ticks: Int,
            personalityMode: Int,
            outInfo: IntArray,
        ): Int

        @JvmStatic
        private external fun nativeGetRenderState(
            handle: Long,
            outTanks: FloatArray,
            outProjs: FloatArray,
            outEvents: FloatArray,
            outCounts: IntArray,
        ): Int
    }

    private var handle: Long = nativeCreate(initialMapId)

    // Preallocated Zero-GC buffers
    val mapDims = IntArray(4)
    var mapWidthMm: Int = 1_500_000
        private set
    var mapHeightMm: Int = 1_500_000
        private set
    var gridW: Int = 300
        private set
    var gridH: Int = 300
        private set
    var mapCells: ByteArray = ByteArray(300 * 300)
        private set

    val tankData = FloatArray(MAX_TANKS * TANK_STRIDE)
    val prevTankData = FloatArray(MAX_TANKS * TANK_STRIDE)
    val projData = FloatArray(MAX_PROJECTILES * PROJ_STRIDE)
    val eventData = FloatArray(MAX_EVENTS * EVENT_STRIDE)
    val counts = IntArray(8) // [active, projs, events, tick, t0_alive, t1_alive, done, winner]
    val stepInfo = IntArray(6)

    @Synchronized
    fun reset(seed: Long, mapId: Int, compMode: Int = 0, nPerTeam: Int = 20) {
        if (handle == 0L) return
        nativeReset(handle, seed, mapId, compMode, nPerTeam)
        nativeGetMapDims(handle, mapDims)
        mapWidthMm = mapDims[0]
        mapHeightMm = mapDims[1]
        gridW = mapDims[2]
        gridH = mapDims[3]
        if (mapCells.size != gridW * gridH) {
            mapCells = ByteArray(gridW * gridH)
        }
        nativeCopyMapCells(handle, mapCells)
        pullRenderState()
        System.arraycopy(tankData, 0, prevTankData, 0, tankData.size)
    }

    @Synchronized
    fun stepTicks(ticks: Int = 1, personalityMode: Int = 0) {
        if (handle == 0L) return
        System.arraycopy(tankData, 0, prevTankData, 0, tankData.size)
        nativeStepSandbox(handle, ticks, personalityMode, stepInfo)
        pullRenderState()
    }

    @Synchronized
    fun pullRenderState() {
        if (handle == 0L) return
        nativeGetRenderState(handle, tankData, projData, eventData, counts)
    }

    @Synchronized
    fun paintCircle(cxMm: Int, cyMm: Int, radiusMm: Int, flag: Int, clear: Boolean) {
        if (handle == 0L) return
        nativePaintCircle(handle, cxMm, cyMm, radiusMm, flag, clear)
        nativeCopyMapCells(handle, mapCells)
    }

    @Synchronized
    fun destroy() {
        if (handle != 0L) {
            nativeDestroy(handle)
            handle = 0L
        }
    }
}
