package com.dysrupit.ani.utils

import java.text.DateFormat
import java.text.ParseException
import java.text.SimpleDateFormat
import java.util.Locale

/**
 * Formats a scan timestamp from the API (UTC ISO-8601, e.g. "2026-11-19T08:30:12.123456+00:00")
 * in the phone's time zone and locale. Returns the input unchanged if it can't be parsed.
 */
fun formatScanTime(iso: String): String {
    // SimpleDateFormat can't read microseconds (java.time needs API 26; minSdk is 24), so drop the fraction.
    val withoutFraction = iso.replace(Regex("\\.\\d+"), "")
    val date = try {
        SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ssXXX", Locale.US).parse(withoutFraction)
    } catch (e: ParseException) {
        null
    } ?: return iso
    return DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.SHORT).format(date)
}
