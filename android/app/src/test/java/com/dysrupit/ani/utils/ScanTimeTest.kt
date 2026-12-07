package com.dysrupit.ani.utils

import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.util.Locale
import java.util.TimeZone

class ScanTimeTest {
    private val originalZone = TimeZone.getDefault()
    private val originalLocale = Locale.getDefault()

    @Before
    fun setUp() {
        TimeZone.setDefault(TimeZone.getTimeZone("Asia/Manila"))
        Locale.setDefault(Locale.US)
    }

    @After
    fun tearDown() {
        TimeZone.setDefault(originalZone)
        Locale.setDefault(originalLocale)
    }

    @Test
    fun utcWithMicrosecondsIsShownInLocalTime() {
        val shown = formatScanTime("2026-11-19T08:30:12.123456+00:00")
        assertTrue(shown, shown.contains("Nov 19") && shown.contains("4:30"))
    }

    @Test
    fun crossingMidnightMovesToNextDay() {
        val shown = formatScanTime("2026-11-19T20:00:00+00:00")
        assertTrue(shown, shown.contains("Nov 20") && shown.contains("4:00"))
    }

    @Test
    fun unparseableInputIsReturnedUnchanged() {
        assertEquals("yesterday", formatScanTime("yesterday"))
    }
}
