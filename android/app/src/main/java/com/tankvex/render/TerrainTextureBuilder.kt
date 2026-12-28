package com.tankvex.render

import android.opengl.GLES30
import com.tankvex.sim.NativeTankSim
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Multi-tone 16-bit Pixel-Art GPU Terrain Texture Builder (`4x4` micro-pixels per 5m map cell).
 * Zero flat 1-color cells: renders sunlit meadow grassland with grass tufts, muddy/rocky 30m
 * rough boundary border, layered pine forest clusters, 2.5D stepped rocky ridges with south/east
 * drop shadows, cracked stone ruins/obstacles, and sandbag/concrete cover blocks.
 *
 * Supports partial `glTexSubImage2D` dirty-rect updates for 60 FPS WorldBox terrain painting.
 */
class TerrainTextureBuilder(val gridW: Int, val gridH: Int) {
    companion object {
        const val SUB = 4 // 4x4 micro-pixels per 5m map cell -> 1200x1200 for 300x300 map
        private const val BORDER_CELLS = 6 // 30m organic rough terrain border
    }

    val texW = gridW * SUB
    val texH = gridH * SUB
    private val rgbaBuf: ByteBuffer =
        ByteBuffer.allocateDirect(texW * texH * 4).order(ByteOrder.nativeOrder())
    private val dirtyBuf: ByteBuffer =
        ByteBuffer.allocateDirect(64 * SUB * 64 * SUB * 4).order(ByteOrder.nativeOrder())

    var textureId: Int = 0
        private set

    fun initGlTexture(cells: ByteArray) {
        if (textureId == 0) {
            val ids = IntArray(1)
            GLES30.glGenTextures(1, ids, 0)
            textureId = ids[0]
        }
        renderRegionToBuffer(cells, 0, 0, gridW - 1, gridH - 1, rgbaBuf, texW)
        rgbaBuf.position(0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, textureId)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_NEAREST)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_NEAREST)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexImage2D(
            GLES30.GL_TEXTURE_2D,
            0,
            GLES30.GL_RGBA,
            texW,
            texH,
            0,
            GLES30.GL_RGBA,
            GLES30.GL_UNSIGNED_BYTE,
            rgbaBuf,
        )
    }

    fun updateSubRegion(cells: ByteArray, gx0: Int, gy0: Int, gx1: Int, gy1: Int) {
        if (textureId == 0) return
        val x0 = gx0.coerceIn(0, gridW - 1)
        val y0 = gy0.coerceIn(0, gridH - 1)
        val x1 = gx1.coerceIn(x0, gridW - 1)
        val y1 = gy1.coerceIn(y0, gridH - 1)
        val cw = x1 - x0 + 1
        val ch = y1 - y0 + 1
        if (cw > 64 || ch > 64) {
            initGlTexture(cells)
            return
        }
        val pw = cw * SUB
        val ph = ch * SUB
        renderRegionToBuffer(cells, x0, y0, x1, y1, dirtyBuf, pw)
        dirtyBuf.position(0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, textureId)
        GLES30.glTexSubImage2D(
            GLES30.GL_TEXTURE_2D,
            0,
            x0 * SUB,
            y0 * SUB,
            pw,
            ph,
            GLES30.GL_RGBA,
            GLES30.GL_UNSIGNED_BYTE,
            dirtyBuf,
        )
    }

    private fun hash2d(x: Int, y: Int): Int {
        var h = x * 374761393 + y * 668265263
        h = (h xor (h ushr 13)) * 1274126177
        return h xor (h ushr 16)
    }

    private fun renderRegionToBuffer(
        cells: ByteArray,
        gx0: Int,
        gy0: Int,
        gx1: Int,
        gy1: Int,
        out: ByteBuffer,
        rowPixels: Int,
    ) {
        for (gy in gy0..gy1) {
            for (gx in gx0..gx1) {
                val flag = cells[gy * gridW + gx].toInt() and 0xFF
                val nearEdge = gx < BORDER_CELLS || gx >= gridW - BORDER_CELLS ||
                    gy < BORDER_CELLS || gy >= gridH - BORDER_CELLS
                val cellHash = hash2d(gx, gy)

                val southFlag = if (gy > 0) cells[(gy - 1) * gridW + gx].toInt() and 0xFF else flag
                val eastFlag = if (gx + 1 < gridW) cells[gy * gridW + (gx + 1)].toInt() and 0xFF else flag
                val northFlag = if (gy + 1 < gridH) cells[(gy + 1) * gridW + gx].toInt() and 0xFF else flag
                val westFlag = if (gx > 0) cells[gy * gridW + (gx - 1)].toInt() and 0xFF else flag

                for (sy in 0 until SUB) {
                    val py = (gy - gy0) * SUB + sy
                    for (sx in 0 until SUB) {
                        val px = (gx - gx0) * SUB + sx
                        val mh = hash2d(gx * SUB + sx, gy * SUB + sy)
                        val color = sampleMicroPixel(
                            flag, nearEdge, cellHash, mh, sx, sy,
                            northFlag, southFlag, eastFlag, westFlag,
                        )
                        val off = (py * rowPixels + px) * 4
                        out.put(off, (color and 0xFF).toByte())
                        out.put(off + 1, ((color ushr 8) and 0xFF).toByte())
                        out.put(off + 2, ((color ushr 16) and 0xFF).toByte())
                        out.put(off + 3, 0xFF.toByte())
                    }
                }
            }
        }
    }

    private fun sampleMicroPixel(
        flag: Int,
        nearEdge: Boolean,
        ch: Int,
        mh: Int,
        sx: Int,
        sy: Int,
        northFlag: Int,
        southFlag: Int,
        eastFlag: Int,
        westFlag: Int,
    ): Int {
        // 1. Obstacles / Cracked Stone Ruins (highest visual priority)
        if ((flag and NativeTankSim.CELL_BLOCKER) != 0) {
            val isSouthEdge = sy == 0 && (southFlag and NativeTankSim.CELL_BLOCKER) == 0
            val isEastEdge = sx == SUB - 1 && (eastFlag and NativeTankSim.CELL_BLOCKER) == 0
            val isNorthEdge = sy == SUB - 1 && (northFlag and NativeTankSim.CELL_BLOCKER) == 0
            val isWestEdge = sx == 0 && (westFlag and NativeTankSim.CELL_BLOCKER) == 0
            return when {
                isSouthEdge || isEastEdge -> rgb(58, 54, 52) // dark cast rim
                isNorthEdge || isWestEdge -> rgb(162, 154, 142) // sunlit stone bevel
                (sx == 1 && sy == 2 && (ch and 3) == 0) || (mh and 15) == 0 -> rgb(74, 68, 64) // crack/mortar
                (mh and 3) == 0 -> rgb(138, 130, 118)
                else -> rgb(116, 108, 98)
            }
        }

        // 2. Cover / Sandbag & Concrete Parapets
        if ((flag and NativeTankSim.CELL_COVER) != 0) {
            return when {
                sy == 0 || sx == SUB - 1 -> rgb(96, 84, 64)
                sy == SUB - 1 || sx == 0 -> rgb(198, 178, 136)
                (sx + sy) % 2 == 0 -> rgb(172, 152, 114)
                else -> rgb(150, 132, 98)
            }
        }

        // 3. Layered Pixel Forest (dark trunk shadow + mid-green canopy + sunlit top-left crown)
        if ((flag and NativeTankSim.CELL_FOREST) != 0) {
            val isCanopyCore = (sx == 1 || sx == 2) && (sy == 1 || sy == 2)
            return when {
                sx == 1 && sy == 2 -> rgb(76, 138, 58) // sunlit top-left crown
                isCanopyCore -> rgb(44, 96, 42)        // mid pine canopy
                sx == 3 && sy == 0 -> rgb(24, 52, 26)  // dark trunk/canopy shadow
                (mh and 3) == 0 -> rgb(54, 110, 46)
                else -> rgb(34, 74, 34)
            }
        }

        // 4. Stepped 2.5D Rocky Ridge (sunlit plateau + dark south/east cliff edge)
        if ((flag and NativeTankSim.CELL_RIDGE) != 0) {
            val isCliffS = sy == 0 && (southFlag and NativeTankSim.CELL_RIDGE) == 0
            val isCliffE = sx == SUB - 1 && (eastFlag and NativeTankSim.CELL_RIDGE) == 0
            val isRimN = sy == SUB - 1 && (northFlag and NativeTankSim.CELL_RIDGE) == 0
            val isRimW = sx == 0 && (westFlag and NativeTankSim.CELL_RIDGE) == 0
            return when {
                isCliffS || isCliffE -> rgb(82, 80, 74)
                isRimN || isRimW -> rgb(174, 168, 150)
                (mh and 7) == 0 -> rgb(132, 128, 114)
                else -> rgb(152, 146, 130)
            }
        }

        // 5. Organic 30m Boundary Rough Terrain (muddy/rocky off-road drag zone)
        if (nearEdge) {
            return when (mh and 7) {
                0 -> rgb(118, 96, 66) // pebble/sand
                1, 2 -> rgb(96, 82, 54) // dark mud
                3 -> rgb(88, 102, 56) // scrub grass
                else -> rgb(108, 90, 60)
            }
        }

        // 6. Sunlit 16-bit Meadow Grassland (multi-shade grass + tufts + subtle dirt speckles)
        return when (mh and 15) {
            0 -> rgb(138, 174, 82)   // sunlit grass tuft highlight
            1, 2 -> rgb(104, 142, 62) // deeper grass blade
            3 -> rgb(124, 152, 74)   // warm olive grass
            4 -> rgb(136, 132, 78)   // subtle dry dirt speckle
            else -> if (((ch + sx + sy) and 1) == 0) rgb(118, 156, 70) else rgb(112, 150, 66)
        }
    }

    private fun rgb(r: Int, g: Int, b: Int): Int =
        (r and 0xFF) or ((g and 0xFF) shl 8) or ((b and 0xFF) shl 16)
}
