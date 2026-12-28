package com.tankvex.render

import android.opengl.GLES30
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Procedural 16-bit Pixel-Art Sprite Atlas (512x256 RGBA = 16x8 grid of 32x32 sprites).
 * Uploaded with GL_NEAREST for razor-sharp WorldBox-style crispness at all zoom levels.
 *
 * Layout (col, row):
 * - Rows 0..3: Blue Team (0=Light, 1=Medium, 2=Heavy, 3=TD/Artillery)
 * - Rows 4..7: Red Team  (4=Light, 5=Medium, 6=Heavy, 7=TD/Artillery)
 *   - Col 0: Hull Frame A (tread phase 0)
 *   - Col 1: Hull Frame B (tread phase 1)
 *   - Col 2: Independent Turret (pointing +X right)
 *   - Col 3: Charred Blackened Wreck
 * - Col 4, Rows 0..3: Soft pixel drop-shadow per class
 * - Col 5, Rows 0..2: Muzzle flash frames 0..2
 * - Col 6, Rows 0..3: Explosion frames 0..3
 * - Col 7, Row 0: Scorch crater decal
 * - Col 7, Row 1: Ricochet spark burst
 * - Col 7, Row 2: Damaged tank smoke puff
 * - Col 7, Row 3: Glowing AP shell tracer
 * - Col 7, Row 4: Persistent pixel track mark
 */
object PixelArtAtlas {
    const val ATLAS_W = 512
    const val ATLAS_H = 256
    const val TILE = 32
    const val COLS = ATLAS_W / TILE // 16
    const val ROWS = ATLAS_H / TILE // 8

    private data class TeamPalette(
        val outline: Int,
        val dark: Int,
        val mid: Int,
        val base: Int,
        val light: Int,
        val highlight: Int,
        val accent: Int,
    )

    private val BLUE_PAL = TeamPalette(
        outline = rgba(16, 22, 34, 255),
        dark = rgba(31, 56, 98, 255),
        mid = rgba(46, 86, 148, 255),
        base = rgba(64, 118, 196, 255),
        light = rgba(108, 162, 232, 255),
        highlight = rgba(166, 208, 252, 255),
        accent = rgba(235, 244, 255, 255),
    )

    private val RED_PAL = TeamPalette(
        outline = rgba(34, 14, 16, 255),
        dark = rgba(104, 30, 32, 255),
        mid = rgba(152, 44, 44, 255),
        base = rgba(202, 66, 56, 255),
        light = rgba(236, 112, 82, 255),
        highlight = rgba(252, 168, 124, 255),
        accent = rgba(255, 230, 180, 255),
    )

    private val TREAD_DARK = rgba(28, 30, 34, 255)
    private val TREAD_MID = rgba(56, 60, 66, 255)
    private val TREAD_LINK = rgba(88, 92, 98, 255)
    private val VENT_DARK = rgba(22, 26, 30, 255)
    private val GUN_METAL = rgba(68, 74, 82, 255)
    private val GUN_LIGHT = rgba(116, 124, 134, 255)
    private val GUN_DARK = rgba(36, 40, 46, 255)

    fun createGlTexture(): Int {
        val pixels = IntArray(ATLAS_W * ATLAS_H)

        // Generate all 4 tank classes for Blue (team 0) and Red (team 1)
        for (team in 0..1) {
            val pal = if (team == 0) BLUE_PAL else RED_PAL
            for (cls in 0..3) {
                val row = team * 4 + cls
                drawHull(pixels, col = 0, row = row, cls = cls, pal = pal, treadPhase = 0)
                drawHull(pixels, col = 1, row = row, cls = cls, pal = pal, treadPhase = 1)
                drawTurret(pixels, col = 2, row = row, cls = cls, pal = pal)
                drawWreck(pixels, col = 3, row = row, cls = cls)
            }
        }

        // Drop shadows (Col 4, Rows 0..3)
        for (cls in 0..3) {
            drawShadow(pixels, col = 4, row = cls, cls = cls)
        }

        // Muzzle flash frames (Col 5, Rows 0..2)
        drawMuzzleFlash(pixels, col = 5, row = 0, frame = 0)
        drawMuzzleFlash(pixels, col = 5, row = 1, frame = 1)
        drawMuzzleFlash(pixels, col = 5, row = 2, frame = 2)

        // Explosion frames (Col 6, Rows 0..3)
        for (f in 0..3) {
            drawExplosion(pixels, col = 6, row = f, frame = f)
        }

        // Utility VFX (Col 7)
        drawScorchCrater(pixels, col = 7, row = 0)
        drawRicochetSparks(pixels, col = 7, row = 1)
        drawSmokePuff(pixels, col = 7, row = 2)
        drawApTracer(pixels, col = 7, row = 3)
        drawTrackMark(pixels, col = 7, row = 4)

        val buf = ByteBuffer.allocateDirect(ATLAS_W * ATLAS_H * 4).order(ByteOrder.nativeOrder())
        for (p in pixels) {
            buf.put((p and 0xFF).toByte())
            buf.put(((p ushr 8) and 0xFF).toByte())
            buf.put(((p ushr 16) and 0xFF).toByte())
            buf.put(((p ushr 24) and 0xFF).toByte())
        }
        buf.position(0)

        val tex = IntArray(1)
        GLES30.glGenTextures(1, tex, 0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, tex[0])
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_NEAREST)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_NEAREST)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexImage2D(
            GLES30.GL_TEXTURE_2D,
            0,
            GLES30.GL_RGBA,
            ATLAS_W,
            ATLAS_H,
            0,
            GLES30.GL_RGBA,
            GLES30.GL_UNSIGNED_BYTE,
            buf,
        )
        return tex[0]
    }

    private fun rgba(r: Int, g: Int, b: Int, a: Int): Int {
        return (r and 0xFF) or ((g and 0xFF) shl 8) or ((b and 0xFF) shl 16) or ((a and 0xFF) shl 24)
    }

    private fun setPx(buf: IntArray, col: Int, row: Int, x: Int, y: Int, color: Int) {
        if (x !in 0 until TILE || y !in 0 until TILE) return
        val ax = col * TILE + x
        val ay = row * TILE + y
        buf[ay * ATLAS_W + ax] = color
    }

    private fun fillRect(buf: IntArray, col: Int, row: Int, x0: Int, y0: Int, x1: Int, y1: Int, color: Int) {
        for (y in y0..y1) {
            for (x in x0..x1) {
                setPx(buf, col, row, x, y, color)
            }
        }
    }

    private fun drawHull(buf: IntArray, col: Int, row: Int, cls: Int, pal: TeamPalette, treadPhase: Int) {
        // Distinct 16-bit silhouette dimensions per tank class (facing +X right)
        val (x0, x1, y0, y1, treadH) = when (cls) {
            0 -> intArrayOf(6, 25, 9, 22, 3)   // Light: compact nimble hull, narrow treads
            1 -> intArrayOf(5, 26, 7, 24, 4)   // Medium: balanced classic MBT
            2 -> intArrayOf(3, 28, 5, 26, 5)   // Heavy: wide armored hull, thick treads
            else -> intArrayOf(4, 27, 7, 24, 4) // TD / Artillery: long low-profile chassis
        }

        // 1. Treads (top and bottom tracks with animated pixel links)
        for (x in (x0 - 1)..(x1 + 1)) {
            val link = ((x + treadPhase) and 1) == 0
            val cOuter = TREAD_DARK
            val cInner = if (link) TREAD_LINK else TREAD_MID
            // Top tread
            for (ty in y0 until (y0 + treadH)) {
                val c = if (ty == y0 || x == x0 - 1 || x == x1 + 1) cOuter else cInner
                setPx(buf, col, row, x, ty, c)
            }
            // Bottom tread
            for (ty in (y1 - treadH + 1)..y1) {
                val c = if (ty == y1 || x == x0 - 1 || x == x1 + 1) cOuter else cInner
                setPx(buf, col, row, x, ty, c)
            }
        }

        // 2. Main armored hull body with 1px dark outline
        val hy0 = y0 + treadH - 1
        val hy1 = y1 - treadH + 1
        fillRect(buf, col, row, x0, hy0, x1, hy1, pal.outline)
        fillRect(buf, col, row, x0 + 1, hy0 + 1, x1 - 1, hy1 - 1, pal.base)

        // 3. Directional top-left sunlit highlight & bottom-right recessed shading
        fillRect(buf, col, row, x0 + 1, hy0 + 1, x1 - 2, hy0 + 2, pal.light)
        fillRect(buf, col, row, x0 + 1, hy0 + 1, x0 + 2, hy1 - 2, pal.light)
        setPx(buf, col, row, x0 + 1, hy0 + 1, pal.highlight)
        fillRect(buf, col, row, x0 + 2, hy1 - 2, x1 - 1, hy1 - 1, pal.dark)
        fillRect(buf, col, row, x1 - 2, hy0 + 2, x1 - 1, hy1 - 1, pal.mid)

        // 4. Sloped glacis nose plate (+X front)
        fillRect(buf, col, row, x1 - 4, hy0 + 2, x1 - 2, hy1 - 2, pal.light)
        setPx(buf, col, row, x1 - 2, hy0 + 3, pal.accent) // headlight / visor glint
        setPx(buf, col, row, x1 - 2, hy1 - 3, pal.accent)

        // 5. Rear engine deck vents (left side, -X rear)
        for (vy in (hy0 + 3)..(hy1 - 3) step 2) {
            fillRect(buf, col, row, x0 + 2, vy, x0 + 5, vy, VENT_DARK)
        }

        // 6. Side skirts for Medium/Heavy
        if (cls == 1 || cls == 2) {
            fillRect(buf, col, row, x0 + 2, hy0, x1 - 2, hy0, pal.mid)
            fillRect(buf, col, row, x0 + 2, hy1, x1 - 2, hy1, pal.dark)
        }

        // 7. Forward driver hatch
        fillRect(buf, col, row, x1 - 6, hy0 + 3, x1 - 5, hy0 + 4, pal.dark)
    }

    private fun drawTurret(buf: IntArray, col: Int, row: Int, cls: Int, pal: TeamPalette) {
        val cy = 15
        when (cls) {
            0 -> {
                // Light Tank: compact nimble turret, slim barrel
                fillRect(buf, col, row, 11, 11, 19, 20, pal.outline)
                fillRect(buf, col, row, 12, 12, 18, 19, pal.base)
                fillRect(buf, col, row, 12, 12, 17, 13, pal.light)
                fillRect(buf, col, row, 13, 18, 18, 19, pal.dark)
                // Cupola hatch
                fillRect(buf, col, row, 13, 14, 15, 16, pal.mid)
                setPx(buf, col, row, 13, 14, pal.highlight)
                // Slim gun barrel
                fillRect(buf, col, row, 19, cy, 28, cy + 1, GUN_DARK)
                fillRect(buf, col, row, 19, cy, 27, cy, GUN_LIGHT)
            }
            1 -> {
                // Medium Tank: classic MBT turret + cupola + standard cannon
                fillRect(buf, col, row, 10, 10, 20, 21, pal.outline)
                fillRect(buf, col, row, 11, 11, 19, 20, pal.base)
                fillRect(buf, col, row, 11, 11, 18, 12, pal.light)
                fillRect(buf, col, row, 11, 11, 12, 18, pal.light)
                fillRect(buf, col, row, 12, 19, 19, 20, pal.dark)
                // Cupola + mantlet
                fillRect(buf, col, row, 12, 13, 15, 16, pal.dark)
                fillRect(buf, col, row, 13, 14, 14, 15, pal.highlight)
                fillRect(buf, col, row, 19, 13, 21, 18, pal.mid)
                // Standard cannon + bore evacuator
                fillRect(buf, col, row, 21, cy, 30, cy + 1, GUN_DARK)
                fillRect(buf, col, row, 21, cy, 29, cy, GUN_LIGHT)
                fillRect(buf, col, row, 24, cy - 1, 26, cy + 2, GUN_METAL)
            }
            2 -> {
                // Heavy Tank: large angular turret with rear bustle + heavy long barrel + muzzle brake
                fillRect(buf, col, row, 7, 9, 20, 22, pal.outline)
                fillRect(buf, col, row, 8, 10, 19, 21, pal.base)
                // Rear bustle rack
                fillRect(buf, col, row, 8, 11, 10, 20, pal.dark)
                fillRect(buf, col, row, 9, 12, 10, 19, pal.mid)
                // Sunlit top bevel
                fillRect(buf, col, row, 11, 10, 19, 12, pal.light)
                setPx(buf, col, row, 11, 10, pal.highlight)
                fillRect(buf, col, row, 11, 19, 19, 21, pal.dark)
                // Heavy cupola
                fillRect(buf, col, row, 12, 13, 16, 17, pal.dark)
                fillRect(buf, col, row, 13, 14, 15, 16, pal.light)
                // Heavy mantlet + thick barrel + prominent muzzle brake
                fillRect(buf, col, row, 19, 12, 21, 19, GUN_METAL)
                fillRect(buf, col, row, 21, cy - 1, 30, cy + 2, GUN_DARK)
                fillRect(buf, col, row, 21, cy, 29, cy + 1, GUN_METAL)
                fillRect(buf, col, row, 21, cy, 29, cy, GUN_LIGHT)
                fillRect(buf, col, row, 29, cy - 1, 31, cy + 2, pal.outline)
                setPx(buf, col, row, 30, cy, GUN_LIGHT)
            }
            else -> {
                // TD / Artillery: low-profile casemate superstructure + extra-long high-velocity barrel
                fillRect(buf, col, row, 8, 10, 19, 21, pal.outline)
                fillRect(buf, col, row, 9, 11, 18, 20, pal.base)
                fillRect(buf, col, row, 9, 11, 17, 12, pal.light)
                fillRect(buf, col, row, 10, 19, 18, 20, pal.dark)
                fillRect(buf, col, row, 11, 13, 15, 18, pal.mid)
                // Extra-long high-velocity barrel
                fillRect(buf, col, row, 19, cy, 31, cy + 1, GUN_DARK)
                fillRect(buf, col, row, 19, cy, 31, cy, GUN_LIGHT)
                fillRect(buf, col, row, 30, cy - 1, 31, cy + 2, GUN_METAL)
            }
        }
    }

    private fun drawWreck(buf: IntArray, col: Int, row: Int, cls: Int) {
        val ashDark = rgba(24, 22, 22, 255)
        val ashMid = rgba(46, 42, 40, 255)
        val ashLight = rgba(74, 68, 64, 255)
        val ember = rgba(196, 78, 28, 255)
        val pad = if (cls == 2) 4 else 6
        fillRect(buf, col, row, pad, pad + 2, 31 - pad, 31 - pad - 2, ashDark)
        fillRect(buf, col, row, pad + 2, pad + 4, 29 - pad, 29 - pad - 4, ashMid)
        // Broken askew turret rubble + faint ember glow
        fillRect(buf, col, row, 11, 11, 20, 19, ashDark)
        fillRect(buf, col, row, 12, 12, 18, 17, ashLight)
        setPx(buf, col, row, 14, 15, ember)
        setPx(buf, col, row, 15, 14, ember)
        setPx(buf, col, row, 17, 16, ember)
    }

    private fun drawShadow(buf: IntArray, col: Int, row: Int, cls: Int) {
        val sh = rgba(10, 14, 12, 105)
        val shEdge = rgba(10, 14, 12, 55)
        val (x0, x1, y0, y1) = when (cls) {
            0 -> intArrayOf(6, 26, 9, 23)
            1 -> intArrayOf(5, 27, 7, 25)
            2 -> intArrayOf(3, 29, 5, 27)
            else -> intArrayOf(4, 28, 7, 25)
        }
        fillRect(buf, col, row, x0, y0, x1, y1, shEdge)
        fillRect(buf, col, row, x0 + 1, y0 + 1, x1 - 1, y1 - 1, sh)
    }

    private fun drawMuzzleFlash(buf: IntArray, col: Int, row: Int, frame: Int) {
        val core = rgba(255, 252, 210, 255)
        val orange = rgba(255, 156, 36, 235)
        val smoke = rgba(180, 176, 168, 160)
        when (frame) {
            0 -> {
                fillRect(buf, col, row, 6, 12, 22, 19, orange)
                fillRect(buf, col, row, 8, 14, 18, 17, core)
                fillRect(buf, col, row, 22, 14, 28, 17, orange)
            }
            1 -> {
                fillRect(buf, col, row, 8, 10, 26, 21, orange)
                fillRect(buf, col, row, 10, 13, 20, 18, core)
                fillRect(buf, col, row, 12, 8, 22, 23, smoke)
            }
            else -> {
                fillRect(buf, col, row, 10, 9, 24, 22, smoke)
                fillRect(buf, col, row, 14, 12, 22, 19, rgba(210, 206, 198, 120))
            }
        }
    }

    private fun drawExplosion(buf: IntArray, col: Int, row: Int, frame: Int) {
        val cx = 15.5f
        val cy = 15.5f
        val maxR = when (frame) {
            0 -> 7.5f
            1 -> 11.5f
            2 -> 14.0f
            else -> 15.0f
        }
        for (y in 0 until TILE) {
            for (x in 0 until TILE) {
                val dx = x - cx
                val dy = y - cy
                val d = kotlin.math.sqrt(dx * dx + dy * dy)
                val jitter = (((x * 73 + y * 137 + frame * 31) and 7) - 3) * 0.45f
                val r = d + jitter
                if (r > maxR) continue
                val c = when (frame) {
                    0 -> if (r < 4.5f) rgba(255, 255, 230, 255) else rgba(255, 196, 56, 240)
                    1 -> when {
                        r < 5.0f -> rgba(255, 250, 205, 255)
                        r < 8.5f -> rgba(255, 148, 32, 245)
                        else -> rgba(206, 58, 26, 220)
                    }
                    2 -> when {
                        r < 5.5f -> rgba(246, 128, 34, 230)
                        r < 10.0f -> rgba(168, 48, 26, 210)
                        else -> rgba(56, 52, 50, 185)
                    }
                    else -> if (r > 6.0f) rgba(48, 46, 46, 145) else rgba(76, 70, 68, 95)
                }
                setPx(buf, col, row, x, y, c)
            }
        }
    }

    private fun drawScorchCrater(buf: IntArray, col: Int, row: Int) {
        val cx = 15.5f
        val cy = 15.5f
        for (y in 0 until TILE) {
            for (x in 0 until TILE) {
                val d = kotlin.math.hypot((x - cx).toDouble(), (y - cy).toDouble()).toFloat()
                if (d < 6.0f) {
                    setPx(buf, col, row, x, y, rgba(24, 20, 18, 190))
                } else if (d < 10.5f) {
                    setPx(buf, col, row, x, y, rgba(46, 38, 32, 130))
                }
            }
        }
    }

    private fun drawRicochetSparks(buf: IntArray, col: Int, row: Int) {
        val bright = rgba(255, 252, 200, 255)
        val gold = rgba(255, 198, 64, 240)
        val rays = arrayOf(
            intArrayOf(15, 15), intArrayOf(19, 11), intArrayOf(22, 8),
            intArrayOf(20, 16), intArrayOf(24, 17), intArrayOf(18, 20),
            intArrayOf(12, 12), intArrayOf(9, 10), intArrayOf(11, 19),
        )
        for ((idx, pt) in rays.withIndex()) {
            val c = if (idx % 2 == 0) bright else gold
            fillRect(buf, col, row, pt[0], pt[1], pt[0] + 1, pt[1] + 1, c)
        }
    }

    private fun drawSmokePuff(buf: IntArray, col: Int, row: Int) {
        val cx = 15.5f
        val cy = 15.5f
        for (y in 0 until TILE) {
            for (x in 0 until TILE) {
                val d = kotlin.math.hypot((x - cx).toDouble(), (y - cy).toDouble()).toFloat()
                if (d < 9.5f) {
                    val c = if (y < 14) rgba(96, 94, 92, 165) else rgba(52, 50, 50, 185)
                    setPx(buf, col, row, x, y, c)
                }
            }
        }
    }

    private fun drawApTracer(buf: IntArray, col: Int, row: Int) {
        // Horizontal glowing AP tracer pointing +X
        fillRect(buf, col, row, 4, 15, 24, 16, rgba(255, 136, 28, 195))
        fillRect(buf, col, row, 14, 15, 27, 16, rgba(255, 220, 96, 245))
        fillRect(buf, col, row, 22, 15, 29, 16, rgba(255, 255, 240, 255))
    }

    private fun drawTrackMark(buf: IntArray, col: Int, row: Int) {
        val rut = rgba(48, 42, 28, 105)
        fillRect(buf, col, row, 6, 8, 25, 11, rut)
        fillRect(buf, col, row, 6, 20, 25, 23, rut)
    }
}
