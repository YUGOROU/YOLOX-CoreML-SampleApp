//
//  DetectionResult.swift
//  YOLOXCoreMLSampleApp
//
//  Created by Claude Code
//

import Foundation
import CoreGraphics

struct DetectionResult: Identifiable {
    let id = UUID()
    let boundingBox: CGRect
    let confidence: Float
    let classLabel: String
}
