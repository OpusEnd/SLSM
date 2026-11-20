// ImageJ Groovy Script
// 批量 TrackMate - ROI掩膜限制检测区域 + 轨迹长度过滤

import java.io.*
import ij.IJ
import ij.plugin.FolderOpener

import fiji.plugin.trackmate.*
import fiji.plugin.trackmate.detection.LogDetectorFactory
import fiji.plugin.trackmate.tracking.jaqaman.SparseLAPTrackerFactory

// =========================
// 配置区（只改这里）
// =========================
class Config {
    static String BASE_PATH = "E:/WUPA/L_WUPA"
    static int CELL_START = 1
    static int CELL_END = 37
    static String SCATTER_SUBDIR = "sanshe1"
    
    // 是否使用ROI掩膜
    static boolean USE_ROI_MASK = true
    static String MASK_FILE_NAME = "mask.tif"
    
    // 输出文件设置
    static String OUTPUT_SPOTS_FILE = "track_spots.csv"
    static String OUTPUT_FILTERED_FILE = "filtered_track_spots.csv"
    static String OUTPUT_STATS_FILE = "track_statistics.csv"
    static int TRACK_LENGTH_THRESHOLD = 3000
}

// =========================
// 以下代码不需要修改
// =========================

def log(msg) {
    IJ.log(msg.toString())
    println(msg)
}

def ensureDir(path) {
    def dir = new File(path)
    if (!dir.exists()) dir.mkdirs()
}

def loadRoiMask(maskPath) {
    def file = new File(maskPath)
    if (!file.exists()) return null
    def imp = IJ.openImage(maskPath)
    if (imp == null) return null
    if (imp.getBitDepth() != 8) IJ.run(imp, "8-bit", "")
    return imp
}

def applyRoiToImage(imp, roiMaskImp) {
    if (roiMaskImp == null) return imp
    
    def impCopy = imp.duplicate()
    def maskPixels = roiMaskImp.getProcessor().getPixels()
    def maskWidth = roiMaskImp.getWidth()
    def maskHeight = roiMaskImp.getHeight()
    
    def stack = impCopy.getImageStack()
    def nSlices = stack.getSize()
    
    for (i in 1..nSlices) {
        def ip = stack.getProcessor(i)
        def width = ip.getWidth()
        def height = ip.getHeight()
        
        for (y in 0..<Math.min(height, maskHeight)) {
            for (x in 0..<Math.min(width, maskWidth)) {
                if (maskPixels[y * maskWidth + x] == 0) {
                    ip.set(x, y, 0)
                }
            }
        }
        stack.setProcessor(ip, i)
    }
    return impCopy
}

def openSequenceAsTime(scatterPath) {
    def imp = FolderOpener.open(scatterPath)
    if (imp == null) return null
    if (imp.getNFrames() == 1 && imp.getStackSize() > 1) {
        imp.setDimensions(1, 1, imp.getStackSize())
        imp.setOpenAsHyperStack(true)
    }
    return imp
}

def runTrackMate(imp, roiMaskImp) {
    if (roiMaskImp != null) {
        imp = applyRoiToImage(imp, roiMaskImp)
    }
    
    def model = new Model()
    model.setLogger(Logger.IJ_LOGGER)
    def settings = new Settings(imp)
    
    // ========== 检测器参数（根据你的运行日志设置） ==========
    // 日志显示：
    // - target channel: 1
    // - threshold: 20.0
    // - do median filtering: true
    // - radius: 2.5
    // - do subpixel localization: true
    settings.detectorFactory = new LogDetectorFactory()
    def detSettings = new HashMap()
    detSettings.put("DO_SUBPIXEL_LOCALIZATION", true)
    detSettings.put("RADIUS", 2.5d)
    detSettings.put("TARGET_CHANNEL", 1)
    detSettings.put("THRESHOLD", 20.0d)
    detSettings.put("DO_MEDIAN_FILTERING", true)
    settings.detectorSettings = detSettings
    
    log("  ===== Detector Settings =====")
    log("    DO_SUBPIXEL_LOCALIZATION = true")
    log("    RADIUS = 2.5")
    log("    TARGET_CHANNEL = 1")
    log("    THRESHOLD = 20.0")
    log("    DO_MEDIAN_FILTERING = true")
    
    // ========== 追踪器参数（根据你的运行日志设置） ==========
    // 日志显示：
    // - max frame gap: 2
    // - alternative linking cost factor: 1.05
    // - linking max distance: 5.0
    // - gap closing max distance: 5.0
    // - splitting max distance: 15.0
    // - blocking value: Infinity
    // - allow gap closing: true
    // - allow track splitting: false
    // - allow track merging: false
    // - merging max distance: 15.0
    // - cutoff percentile: 0.9
    def trackerFactory = new SparseLAPTrackerFactory()
    settings.trackerFactory = trackerFactory
    def trSettings = trackerFactory.getDefaultSettings()
    trSettings.put("MAX_FRAME_GAP", 2)
    trSettings.put("ALTERNATIVE_LINKING_COST_FACTOR", 1.05d)
    trSettings.put("LINKING_MAX_DISTANCE", 5.0d)
    trSettings.put("GAP_CLOSING_MAX_DISTANCE", 5.0d)
    trSettings.put("SPLITTING_MAX_DISTANCE", 15.0d)
    trSettings.put("MERGING_MAX_DISTANCE", 15.0d)
    trSettings.put("ALLOW_GAP_CLOSING", true)
    trSettings.put("ALLOW_TRACK_SPLITTING", false)
    trSettings.put("ALLOW_TRACK_MERGING", false)
    trSettings.put("CUTOFF_PERCENTILE", 0.9d)
    // BLOCKING_VALUE = Infinity 保持不变（默认）
    settings.trackerSettings = trSettings
    
    log("  ===== Tracker Settings =====")
    log("    MAX_FRAME_GAP = 2")
    log("    ALTERNATIVE_LINKING_COST_FACTOR = 1.05")
    log("    LINKING_MAX_DISTANCE = 5.0")
    log("    GAP_CLOSING_MAX_DISTANCE = 5.0")
    log("    SPLITTING_MAX_DISTANCE = 15.0")
    log("    MERGING_MAX_DISTANCE = 15.0")
    log("    ALLOW_GAP_CLOSING = true")
    log("    ALLOW_TRACK_SPLITTING = false")
    log("    ALLOW_TRACK_MERGING = false")
    log("    CUTOFF_PERCENTILE = 0.9")
    
    settings.addAllAnalyzers()
    def tm = new TrackMate(model, settings)
    
    if (!tm.checkInput()) return [null, "checkInput failed: " + tm.getErrorMessage()]
    if (!tm.execDetection()) return [null, "Detection failed: " + tm.getErrorMessage()]
    if (!tm.execInitialSpotFiltering()) return [null, "Initial spot filtering failed"]
    if (!tm.computeSpotFeatures(true)) return [null, "Spot feature calculation failed"]
    if (!tm.execSpotFiltering(true)) return [null, "Spot filtering failed"]
    if (!tm.execTracking()) return [null, "Tracking failed: " + tm.getErrorMessage()]
    if (!tm.computeTrackFeatures(true)) return [null, "Track feature calculation failed"]
    if (!tm.computeEdgeFeatures(true)) return [null, "Edge feature calculation failed"]
    
    def nSpots = model.getSpots().getNSpots(true)
    def nTracks = model.getTrackModel().trackIDs(true).size()
    log("    detected spots = ${nSpots}, tracks = ${nTracks}")
    
    return [model, null]
}

def getSpotDataRows(model) {
    def trackModel = model.getTrackModel()
    def spots = model.getSpots()
    
    def spotToTrack = [:]
    for (tid in trackModel.trackIDs(true)) {
        for (s in trackModel.trackSpots(tid)) {
            spotToTrack[s.ID()] = tid
        }
    }
    
    def rows = []
    def it = spots.iterator(true)
    while (it.hasNext()) {
        def s = it.next()
        def sid = s.ID()
        def tid = spotToTrack.get(sid, -1)
        if (tid < 0) continue
        
        def frame = s.getFeature("FRAME")
        def frameVal = frame != null ? frame.intValue() : -1
        
        def meanInt = s.getFeature("MEAN_INTENSITY")
        def minInt = s.getFeature("MIN_INTENSITY")
        def maxInt = s.getFeature("MAX_INTENSITY")
        def stdInt = s.getFeature("STANDARD_DEVIATION")
        def totalInt = s.getFeature("TOTAL_INTENSITY")
        
        if (meanInt == null) meanInt = s.getFeature("MEAN_INTENSITY_CH1")
        if (minInt == null) minInt = s.getFeature("MIN_INTENSITY_CH1")
        if (maxInt == null) maxInt = s.getFeature("MAX_INTENSITY_CH1")
        if (stdInt == null) stdInt = s.getFeature("STD_INTENSITY")
        if (totalInt == null) totalInt = s.getFeature("TOTAL_INTENSITY_CH1")
        
        rows << [tid, s.getFeature("POSITION_X"), s.getFeature("POSITION_Y"), frameVal,
                 meanInt, minInt, maxInt, stdInt, totalInt]
    }
    
    rows.sort { a, b -> def cmp = a[0] <=> b[0]; return cmp != 0 ? cmp : a[3] <=> b[3] }
    return rows
}

def exportSpotData(rows, outPath) {
    def header = ["TRACK_ID", "POSITION_X", "POSITION_Y", "FRAME",
                  "MEAN_INTENSITY", "MIN_INTENSITY", "MAX_INTENSITY",
                  "STANDARD_DEVIATION", "TOTAL_INTENSITY"]
    
    new File(outPath).withWriter { w ->
        w.writeLine(header.join(","))
        for (row in rows) {
            w.writeLine(row.collect { it != null ? it.toString() : "" }.join(","))
        }
    }
    log("  点数据: ${rows.size()} 个点 -> ${outPath}")
}

def exportFilteredSpotData(rows, outPath, threshold) {
    def trackLength = [:]
    for (row in rows) trackLength[row[0]] = (trackLength[row[0]] ?: 0) + 1
    
    def filteredRows = rows.findAll { trackLength[it[0]] >= threshold }
    
    def header = ["TRACK_ID", "POSITION_X", "POSITION_Y", "FRAME",
                  "MEAN_INTENSITY", "MIN_INTENSITY", "MAX_INTENSITY",
                  "STANDARD_DEVIATION", "TOTAL_INTENSITY"]
    
    new File(outPath).withWriter { w ->
        w.writeLine(header.join(","))
        for (row in filteredRows) {
            w.writeLine(row.collect { it != null ? it.toString() : "" }.join(","))
        }
    }
    
    def keptTracks = trackLength.count { it.value >= threshold }
    log("  过滤后点数据: ${filteredRows.size()} 个点, ${keptTracks} 条轨迹 (阈值>=${threshold}帧) -> ${outPath}")
}

def exportTrackStatistics(model, outPath) {
    def trackModel = model.getTrackModel()
    def trackIds = trackModel.trackIDs(true).toList()
    
    if (trackIds.isEmpty()) {
        log("  没有轨迹，跳过统计表导出")
        return
    }
    
    def trackFeatures = model.getFeatureModel().getTrackFeatures()
    def featureNames = trackFeatures.findAll { !it.startsWith("TRACK_INDEX") }
    
    def rows = []
    for (tid in trackIds) {
        def row = []
        for (feat in featureNames) {
            def val = model.getFeatureModel().getTrackFeature(tid, feat)
            if (val == null) row << ""
            else if (val instanceof Double || val instanceof Float) {
                def num = val as double
                if (Math.abs(num) > 1000) row << String.format("%.1f", num)
                else if (Math.abs(num) > 100) row << String.format("%.2f", num)
                else row << String.format("%.3f", num)
            } else row << val.toString()
        }
        rows << row
    }
    
    def extendedHeader = ["TRACK_LENGTH"] + featureNames
    def extendedRows = []
    for (int idx = 0; idx < rows.size(); idx++) {
        def length = trackModel.trackSpots(trackIds[idx]).size()
        extendedRows << [length.toString()] + rows[idx]
    }
    
    new File(outPath).withWriter { w ->
        w.writeLine(extendedHeader.join(","))
        for (row in extendedRows) w.writeLine(row.join(","))
    }
    log("  轨迹统计表: ${rows.size()} 条轨迹 -> ${outPath}")
}

def main() {
    def startTime = System.currentTimeMillis()
    def total = Config.CELL_END - Config.CELL_START + 1
    def ok = 0
    def fail = 0
    
    log("=== TrackMate Batch Start ===")
    log("BASE_PATH = ${Config.BASE_PATH}")
    log("SCATTER_SUBDIR = ${Config.SCATTER_SUBDIR}")
    log("USE_ROI_MASK = ${Config.USE_ROI_MASK}")
    if (Config.USE_ROI_MASK) {
        log("MASK_FILE_NAME = ${Config.MASK_FILE_NAME}")
    }
    log("TRACK_LENGTH_THRESHOLD = ${Config.TRACK_LENGTH_THRESHOLD}")
    log("Range = cell_${String.format("%03d", Config.CELL_START)} ~ cell_${String.format("%03d", Config.CELL_END)}")
    log("参数来源: 直接写死在代码中 (半径2.5, 阈值20, 追踪距离5.0)")
    
    for (cellNum in Config.CELL_START..Config.CELL_END) {
        def cellStart = System.currentTimeMillis()
        def cellStr = String.format("cell_%03d", cellNum)
        def cellPath = new File(Config.BASE_PATH, cellStr)
        def scatterPath = new File(cellPath, Config.SCATTER_SUBDIR).toString()
        def outSpots = new File(cellPath, Config.OUTPUT_SPOTS_FILE).toString()
        def outFiltered = new File(cellPath, Config.OUTPUT_FILTERED_FILE).toString()
        def outStats = new File(cellPath, Config.OUTPUT_STATS_FILE).toString()
        
        log("")
        log("[Cell ${cellNum}/${total}] ${cellStr}")
        
        if (!new File(scatterPath).isDirectory()) {
            log("  Skip: sanshe folder not found")
            fail++
            continue
        }
        
        def roiMaskImp = null
        if (Config.USE_ROI_MASK) {
            def maskPath = new File(cellPath, Config.MASK_FILE_NAME).toString()
            log("  Mask path: ${maskPath}")
            
            if (!new File(maskPath).exists()) {
                log("  Skip: mask file not found")
                fail++
                continue
            }
            
            roiMaskImp = loadRoiMask(maskPath)
            if (roiMaskImp == null) {
                log("  Skip: failed to load mask")
                fail++
                continue
            }
            log("  Mask loaded")
        } else {
            log("  No mask (full image detection)")
        }
        
        ensureDir(cellPath.toString())
        
        def imp = openSequenceAsTime(scatterPath)
        if (imp == null) {
            log("  Fail: cannot open sequence")
            fail++
            continue
        }
        
        log("  Dims: C=${imp.getNChannels()} Z=${imp.getNSlices()} T=${imp.getNFrames()} Stack=${imp.getStackSize()}")
        
        def result = runTrackMate(imp, roiMaskImp)
        def model = result[0]
        def err = result[1]
        imp.close()
        
        if (model == null) {
            log("  Fail: ${err}")
            fail++
            continue
        }
        
        try {
            def rows = getSpotDataRows(model)
            exportSpotData(rows, outSpots)
            exportFilteredSpotData(rows, outFiltered, Config.TRACK_LENGTH_THRESHOLD)
            exportTrackStatistics(model, outStats)
            def elapsed = (System.currentTimeMillis() - cellStart) / 1000
            log("  Done. Elapsed: ${elapsed}s")
            ok++
        } catch (Exception e) {
            log("  Export fail: ${e.message}")
            e.printStackTrace()
            fail++
        }
    }
    
    def totalElapsed = (System.currentTimeMillis() - startTime) / 1000
    log("")
    log("=== Batch Finished ===")
    log("Success=${ok}, Fail=${fail}, Total=${total}")
    log("Total elapsed: ${totalElapsed}s (${totalElapsed/60} min)")
}

main()
