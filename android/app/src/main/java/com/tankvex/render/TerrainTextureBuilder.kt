package com.tankvex.render

import android.opengl.GLES30
import com.tankvex.sim.NativeTankSim
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Multi-tone 16-bit Pixel-Art GPU Terrain Texture Builder (`SUB x SUB` micro-pixels per 5m cell).
 * Phase 1.1 visual polish:
 * - Organic notched corners & clustered pixel pine trees (trunk + shadow + sunlit canopy)
 * - Jagged stepped 2.5D rocky ridges with south/east drop shadows & plateau boulders
 * - Weathered cracked stone ruins with moss flecks & mortar lines
 * - Sunlit meadow grassland with grass tufts, tiny wildflowers, and pebbles
 * - Hash-feathered 30m muddy/rocky rough terrain border
 * - Supports dynamic map grids (1.5km / 2.5km / 3.5km) and partial `glTexSubImage2D` brush updates.
 */
class TerrainTextureBuilder(val gridW: Int, val gridH: Int) {
    companion object {
        private const val BORDER_CELLS = 6 // 30m organic rough terrain border
    }

    // 4x4 micro-pixels up to 2.5km (2000x2000), 3x3 for 3.5km (2100x2100) to stay fast & VRAM-friendly
    val sub: Int = if (gridW > 520) 3 else 4
    val texW = gridW * sub
    val texH = gridH * sub

    private val rgbaBuf: ByteBuffer =
        ByteBuffer.allocateDirect(texW * texH * 4).order(ByteOrder.nativeOrder())
    private val dirtyBuf: ByteBuffer =
        ByteBuffer.allocateDirect(64 * sub * 64 * sub * 4).order(ByteOrder.nativeOrder())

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
        val pw = cw * sub
        val ph = ch * sub
        renderRegionToBuffer(cells, x0, y0, x1, y1, dirtyBuf, pw)
        dirtyBuf.position(0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, textureId)
        GLES30.glTexSubImage2D(
            GLES30.GL_TEXTURE_2D,
            0,
            x0 * sub,
            y0 * sub,
            pw,
            ph,
            GLES30.GL_RGBA,
            GLES30.GL_UNSIGNED_BYTE,
            dirtyBuf,
        )
    }

    fun release() {
        if (textureId != 0) {
            GLES30.glDeleteTextures(1, intArrayOf(textureId), 0)
            textureId = 0
        }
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
            val edgeDistY = minOf(gy, gridH - 1 - gy)
            for (gx in gx0..gx1) {
                val flag = cells[gy * gridW + gx].toInt() and 0xFF
                val edgeDist = minOf(minOf(gx, gridW - 1 - gx), edgeDistY)
                val cellHash = hash2d(gx, gy)
                val nearEdge = edgeDist < BORDER_CELLS ||
                    (edgeDist == BORDER_CELLS && (cellHash and 3) == 0)

                val southFlag = if (gy > 0) cells[(gy - 1) * gridW + gx].toInt() and 0xFF else flag
                val eastFlag = if (gx + 1 < gridW) cells[gy * gridW + (gx + 1)].toInt() and 0xFF else flag
                val northFlag = if (gy + 1 < gridH) cells[(gy + 1) * gridW + gx].toInt() and 0xFF else flag
                val westFlag = if (gx > 0) cells[gy * gridW + (gx - 1)].toInt() and 0xFF else flag

                for (sy in 0 until sub) {
                    val py = (gy - gy0) * sub + sy
                    for (sx in 0 until sub) {
                        val px = (gx - gx0) * sub + sx
                        val mh = hash2d(gx * sub + sx, gy * sub + sy)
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
        val last = sub - 1

        // 1. Weathered Cracked Stone Ruins / Obstacles
        if ((flag and NativeTankSim.CELL_BLOCKER) != 0) {
            val openS = (southFlag and NativeTankSim.CELL_BLOCKER) == 0
            val openE = (eastFlag and NativeTankSim.CELL_BLOCKER) == 0
            val openN = (northFlag and NativeTankSim.CELL_BLOCKER) == 0
            val openW = (westFlag and NativeTankSim.CELL_BLOCKER) == 0
            // Organic chipped outer corner
            if ((openS && openE && sx == last && sy == 0 && (ch and 1) == 0) ||
                (openN && openW && sx == 0 && sy == last && (ch and 1) == 0)
            ) {
                return sampleMeadow(nearEdge, ch, mh, sx, sy)
            }
            return when {
                (sy == 0 && openS) || (sx == last && openE) -> rgb(50, 46, 44) // dark cast rim
                (sy == last && openN) || (sx == 0 && openW) -> rgb(168, 160, 146) // sunlit bevel
                (mh and 15) == 0 -> rgb(66, 62, 58) // mortar crack
                (mh and 31) == 5 -> rgb(78, 106, 58) // weathered moss fleck
                (mh and 3) == 0 -> rgb(140, 132, 120)
                else -> rgb(114, 106, 96)
            }
        }

        // 2. Sandbag / Concrete Tactical Cover
        if ((flag and NativeTankSim.CELL_COVER) != 0) {
            return when {
                sy == 0 || sx == last -> rgb(92, 80, 60)
                sy == last || sx == 0 -> rgb(204, 184, 140)
                (sx + sy) % 2 == 0 -> rgb(176, 156, 116)
                else -> rgb(150, 132, 96)
            }
        }

        // 3. Organic Clustered Pine Forest (rounded canopy + trunk + shadow + sunlit crown)
        if ((flag and NativeTankSim.CELL_FOREST) != 0) {
            val openS = (southFlag and NativeTankSim.CELL_FOREST) == 0
            val openE = (eastFlag and NativeTankSim.CELL_FOREST) == 0
            val openN = (northFlag and NativeTankSim.CELL_FOREST) == 0
            val openW = (westFlag and NativeTankSim.CELL_FOREST) == 0
            // Break straight rectangular edges by letting grass peek through outer corners
            val isCornerPixel = (sx == 0 || sx == last) && (sy == 0 || sy == last)
            if (isCornerPixel && (openN || openS || openE || openW) && ((mh and 3) != 0)) {
                return sampleMeadow(nearEdge, ch, mh, sx, sy)
            }
            // Organic tree placement jitter per cell
            val crownX = if (sub == 4) 1 + (ch and 1) else 1
            val crownY = if (sub == 4) 1 + ((ch ushr 1) and 1) else 1
            return when {
                sx == crownX && sy == minOf(last, crownY + 1) -> rgb(90, 154, 62) // sunlit crown
                sx == crownX && sy == crownY -> rgb(50, 110, 44) // mid pine foliage
                sx == crownX && sy == maxOf(0, crownY - 1) && (ch and 3) == 0 -> rgb(74, 48, 28) // trunk peek
                sx == minOf(last, crownX + 1) && sy == maxOf(0, crownY - 1) -> rgb(22, 48, 24) // canopy drop shadow
                (mh and 3) == 0 -> rgb(62, 122, 50)
                (mh and 7) == 1 -> rgb(32, 68, 32)
                else -> rgb(40, 88, 38)
            }
        }

        // 4. Jagged Stepped 2.5D Rocky Ridge
        if ((flag and NativeTankSim.CELL_RIDGE) != 0) {
            val openS = (southFlag and NativeTankSim.CELL_RIDGE) == 0
            val openE = (eastFlag and NativeTankSim.CELL_RIDGE) == 0
            val openN = (northFlag and NativeTankSim.CELL_RIDGE) == 0
            val openW = (westFlag and NativeTankSim.CELL_RIDGE) == 0
            val isOuterCorner = (openS && openE && sx == last && sy == 0) ||
                (openS && openW && sx == 0 && sy == 0) ||
                (openN && openE && sx == last && sy == last) ||
                (openN && openW && sx == 0 && sy == last)
            if (isOuterCorner) {
                return sampleMeadow(nearEdge, ch, mh, sx, sy)
            }
            return when {
                (sy == 0 && openS) || (sx == last && openE) -> rgb(68, 66, 60) // deep cliff drop shadow
                (sy == 1 && openS) || (sx == last - 1 && openE) -> rgb(104, 100, 90) // stepped rock face
                (sy == last && openN) || (sx == 0 && openW) -> rgb(184, 178, 158) // sunlit cliff rim
                (mh and 11) == 0 -> rgb(124, 120, 108) // plateau boulder
                (mh and 7) == 1 -> rgb(168, 162, 144) // warm sandstone highlight
                else -> rgb(148, 142, 126)
            }
        }

        // Cast subtle drop-shadow onto meadow south/east of adjacent ridges or blockers
        if ((northFlag and (NativeTankSim.CELL_BLOCKER or NativeTankSim.CELL_RIDGE)) != 0 && sy == last) {
            return rgb(76, 100, 48)
        }
        if ((westFlag and (NativeTankSim.CELL_BLOCKER or NativeTankSim.CELL_RIDGE)) != 0 && sx == 0) {
            return rgb(80, 104, 50)
        }

        return sampleMeadow(nearEdge, ch, mh, sx, sy)
    }

    private fun sampleMeadow(nearEdge: Boolean, ch: Int, mh: Int, sx: Int, sy: Int): Int {
        // 5. Organic 30m Boundary Rough Terrain (muddy/rocky off-road drag zone)
        if (nearEdge) {
            return when (mh and 7) {
                0 -> rgb(126, 104, 70) // dry sand/pebble
                1, 2 -> rgb(90, 74, 48) // dark mud
                3 -> rgb(84, 98, 52) // scrub grass
                4 -> rgb(114, 110, 96) // edge stone
                else -> rgb(106, 88, 58)
            }
        }

        // 6. Sunlit 16-bit Meadow Grassland (multi-shade grass + tufts + wildflowers + pebbles)
        val detail = mh and 127
        return when {
            detail == 0 -> rgb(222, 210, 108) // tiny yellow meadow flower
            detail == 1 -> rgb(226, 228, 214) // tiny white wildflower
            detail == 2 || detail == 3 -> rgb(134, 136, 124) // small field pebble
            (mh and 15) == 0 -> rgb(142, 178, 84) // sunlit grass tuft
            (mh and 15) == 1 || (mh and 15) == 2 -> rgb(100, 138, 58) // deep grass shadow
            (mh and 15) == 3 -> rgb(126, 156, 74) // warm olive grass
            (mh and 15) == 4 -> rgb(136, 130, 78) // subtle dry earth fleck
            else -> if (((ch + sx + sy) and 1) == 0) rgb(118, 156, 70) else rgb(112, 150, 66)
        }
    }

    private fun rgb(r: Int, g: Int, b: Int): Int =
        (r and 0xFF) or ((g and 0xFF) shl 8) or ((b and 0xFF) shl 16)
}
