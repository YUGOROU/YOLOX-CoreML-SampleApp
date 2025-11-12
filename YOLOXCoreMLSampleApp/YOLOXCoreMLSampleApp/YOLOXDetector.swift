//
//  YOLOXDetector.swift
//  YOLOXCoreMLSampleApp
//
//  Created by Claude Code
//

import UIKit
import CoreML
import CoreImage
import Accelerate

class YOLOXDetector: ObservableObject {
    @Published var detections: [DetectionResult] = []
    @Published var isProcessing = false
    @Published var errorMessage: String?
    @Published var detectedImage: UIImage?  // 検出結果を描画した画像

    private var model: MLModel?
    private let confidenceThreshold: Float = 0.25
    private let iouThreshold: Float = 0.45

    // YOLOXモデルの入力サイズ（学習時のサイズ）
    private let modelInputSize = CGSize(width: 640, height: 640)

    // クリック可能な要素のクラスラベル（YOLOXモデルの学習時のクラス順序）
    private let classLabels = [
        "button",
        "link",
        "text input",
        "dropdown",
        "checkbox",
        "radio button",
        "submit button",
        "navigation menu",
        "icon button",
        "tab",
        "search box",
        "card",
        "image link"
    ]

    // 元の画像サイズを保存（座標変換用）
    private var originalImageSize: CGSize = .zero

    // 元の画像を保存（描画用）
    private var originalImage: UIImage?

    init() {
        setupModel()
    }

    private func setupModel() {
        do {
            // モデルの読み込み - 複数の方法を試す
            var mlModel: MLModel?

            // 方法1: Xcodeがコンパイルした.mlmodelcを探す
            if let modelURL = Bundle.main.url(forResource: "veilmind_yolox_s", withExtension: "mlmodelc") {
                mlModel = try MLModel(contentsOf: modelURL)
            }
            // 方法2: .mlpackageディレクトリを探す（拡張子なし）
            else if let modelURL = Bundle.main.url(forResource: "veilmind_yolox_s", withExtension: nil) {
                // .mlpackageの場合はコンパイルが必要
                let compiledURL = try MLModel.compileModel(at: modelURL)
                mlModel = try MLModel(contentsOf: compiledURL)
            }
            // 方法3: バンドル内を直接検索
            else if let modelURL = Bundle.main.urls(forResourcesWithExtension: "mlmodelc", subdirectory: nil)?
                .first(where: { $0.lastPathComponent.contains("veilmind_yolox_s") }) {
                mlModel = try MLModel(contentsOf: modelURL)
            }
            else {
                errorMessage = "モデルファイルが見つかりません。Xcodeでプロジェクトをクリーンビルドしてください。"
                return
            }

            guard let loadedModel = mlModel else {
                errorMessage = "モデルの読み込みに失敗しました"
                return
            }

            model = loadedModel

            // モデルの入力/出力情報をログ出力（デバッグ用）
            print("=== Model Information ===")
            print("Input descriptions:")
            for input in loadedModel.modelDescription.inputDescriptionsByName {
                print("  - \(input.key): \(input.value)")
            }
            print("Output descriptions:")
            for output in loadedModel.modelDescription.outputDescriptionsByName {
                print("  - \(output.key): \(output.value)")
            }
            print("========================")

        } catch {
            errorMessage = "モデルの読み込みに失敗しました: \(error.localizedDescription)"
        }
    }

    func detect(image: UIImage) {
        guard let model = model else {
            errorMessage = "モデルが初期化されていません"
            return
        }

        guard let cgImage = image.cgImage else {
            errorMessage = "画像の変換に失敗しました"
            return
        }

        // 元の画像を保存
        originalImage = image
        originalImageSize = CGSize(width: cgImage.width, height: cgImage.height)

        isProcessing = true
        detections = []
        errorMessage = nil
        detectedImage = nil  // リセット

        // 画像を640x640にリサイズ
        guard let resizedImage = resizeImage(cgImage, to: modelInputSize) else {
            errorMessage = "画像のリサイズに失敗しました"
            isProcessing = false
            return
        }

        // バックグラウンドで推論を実行
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self = self else { return }

            do {
                // CGImageをMLMultiArrayに変換
                guard let inputArray = self.imageToMLMultiArray(cgImage: resizedImage) else {
                    DispatchQueue.main.async {
                        self.isProcessing = false
                        self.errorMessage = "画像の前処理に失敗しました"
                    }
                    return
                }

                // モデルの入力名を取得（通常は "image" や "input" など）
                guard let inputName = model.modelDescription.inputDescriptionsByName.keys.first else {
                    DispatchQueue.main.async {
                        self.isProcessing = false
                        self.errorMessage = "モデルの入力名を取得できませんでした"
                    }
                    return
                }

                // 推論を実行
                let input = try MLDictionaryFeatureProvider(dictionary: [inputName: inputArray])
                let output = try model.prediction(from: input)

                // 出力名を取得（通常は "output" や複数の出力がある場合も）
                guard let outputName = model.modelDescription.outputDescriptionsByName.keys.first else {
                    DispatchQueue.main.async {
                        self.isProcessing = false
                        self.errorMessage = "モデルの出力名を取得できませんでした"
                    }
                    return
                }

                guard let outputArray = output.featureValue(for: outputName)?.multiArrayValue else {
                    DispatchQueue.main.async {
                        self.isProcessing = false
                        self.errorMessage = "推論結果の取得に失敗しました"
                    }
                    return
                }

                // 出力をパースして検出結果を取得
                let parsedDetections = self.parseYOLOXOutput(outputArray)

                DispatchQueue.main.async {
                    self.isProcessing = false
                    self.detections = parsedDetections

                    // 検出結果を描画した画像を生成
                    if !parsedDetections.isEmpty, let originalImage = self.originalImage {
                        self.detectedImage = self.drawDetections(on: originalImage)
                    }
                }

            } catch {
                DispatchQueue.main.async {
                    self.isProcessing = false
                    self.errorMessage = "推論の実行に失敗しました: \(error.localizedDescription)"
                }
            }
        }
    }

    // 画像を指定サイズにリサイズ（アスペクト比を保持してレターボックス）
    private func resizeImage(_ cgImage: CGImage, to targetSize: CGSize) -> CGImage? {
        let width = cgImage.width
        let height = cgImage.height
        let aspectRatio = CGFloat(width) / CGFloat(height)
        let targetAspectRatio = targetSize.width / targetSize.height

        var drawRect = CGRect.zero
        if aspectRatio > targetAspectRatio {
            // 横長画像: 幅を640に合わせる
            drawRect.size.width = targetSize.width
            drawRect.size.height = targetSize.width / aspectRatio
            drawRect.origin.x = 0
            drawRect.origin.y = (targetSize.height - drawRect.size.height) / 2
        } else {
            // 縦長画像: 高さを640に合わせる
            drawRect.size.height = targetSize.height
            drawRect.size.width = targetSize.height * aspectRatio
            drawRect.origin.x = (targetSize.width - drawRect.size.width) / 2
            drawRect.origin.y = 0
        }

        UIGraphicsBeginImageContextWithOptions(targetSize, false, 1.0)
        defer { UIGraphicsEndImageContext() }

        guard let context = UIGraphicsGetCurrentContext() else { return nil }

        // 背景を黒で塗りつぶし（レターボックス部分）
        context.setFillColor(UIColor.black.cgColor)
        context.fill(CGRect(origin: .zero, size: targetSize))

        // 画像を描画
        context.draw(cgImage, in: drawRect)

        guard let newImage = UIGraphicsGetImageFromCurrentImageContext()?.cgImage else {
            return nil
        }

        return newImage
    }

    // CGImageをMLMultiArrayに変換（YOLOX形式: [1, 3, 640, 640]）
    private func imageToMLMultiArray(cgImage: CGImage) -> MLMultiArray? {
        let width = 640
        let height = 640

        // MLMultiArrayを作成 [1, 3, 640, 640]
        guard let array = try? MLMultiArray(shape: [1, 3, NSNumber(value: height), NSNumber(value: width)], dataType: .float32) else {
            return nil
        }

        // CGImageからピクセルデータを取得
        guard let context = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ) else {
            return nil
        }

        context.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))

        guard let pixelData = context.data else {
            return nil
        }

        let pixels = pixelData.bindMemory(to: UInt8.self, capacity: width * height * 4)

        // ピクセルデータをMLMultiArrayに変換
        // YOLOX形式: [batch, channel, height, width]、値の範囲: 0-255
        let channelStride = width * height
        for y in 0..<height {
            for x in 0..<width {
                let pixelIndex = (y * width + x) * 4
                let arrayIndex = y * width + x

                // RGB各チャンネルを抽出（0-255の範囲を維持）
                let r = Float(pixels[pixelIndex])
                let g = Float(pixels[pixelIndex + 1])
                let b = Float(pixels[pixelIndex + 2])

                // [1, 3, H, W] の形式で格納
                array[arrayIndex] = NSNumber(value: r)  // R channel
                array[channelStride + arrayIndex] = NSNumber(value: g)  // G channel
                array[2 * channelStride + arrayIndex] = NSNumber(value: b)  // B channel
            }
        }

        return array
    }

    // YOLOX出力をパースして検出結果に変換
    private func parseYOLOXOutput(_ output: MLMultiArray) -> [DetectionResult] {
        let shape = output.shape.map { $0.intValue }
        print("Output shape: \(shape)")

        var rawDetections: [(box: CGRect, confidence: Float, classIndex: Int)] = []

        // YOLOXの出力形式を判定
        // 一般的な形式: [1, num_anchors, num_classes + 5]
        // または: [1, 8400, 6] (クラス数が1の場合)

        if shape.count == 3 {
            let numAnchors = shape[1]
            let numFeatures = shape[2]
            let numClasses = numFeatures - 5  // x, y, w, h, objectness を除く

            for i in 0..<numAnchors {
                // インデックス計算: [batch=0, anchor=i, feature]
                let baseIndex = i * numFeatures

                // バウンディングボックスの座標（640x640スケール）
                let x = output[baseIndex].floatValue
                let y = output[baseIndex + 1].floatValue
                let w = output[baseIndex + 2].floatValue
                let h = output[baseIndex + 3].floatValue
                let objectness = output[baseIndex + 4].floatValue

                // クラス確率
                var maxClassScore: Float = 0
                var maxClassIndex = 0
                for c in 0..<numClasses {
                    let classScore = output[baseIndex + 5 + c].floatValue
                    if classScore > maxClassScore {
                        maxClassScore = classScore
                        maxClassIndex = c
                    }
                }

                // 最終的な信頼度 = objectness * class_score
                let confidence = objectness * maxClassScore

                // 閾値チェック
                if confidence >= confidenceThreshold {
                    // 中心座標からコーナー座標に変換
                    let x1 = x - w / 2
                    let y1 = y - h / 2

                    let box = CGRect(x: CGFloat(x1), y: CGFloat(y1), width: CGFloat(w), height: CGFloat(h))
                    rawDetections.append((box: box, confidence: confidence, classIndex: maxClassIndex))
                }
            }
        }

        // NMSを適用
        let nmsDetections = applyNMS(detections: rawDetections, iouThreshold: iouThreshold)

        // DetectionResultに変換（座標を元の画像サイズに変換）
        return nmsDetections.map { detection in
            let originalBox = convertBoxToOriginalImage(
                detection.box,
                modelSize: modelInputSize,
                originalSize: originalImageSize
            )

            let label = detection.classIndex < classLabels.count ? classLabels[detection.classIndex] : "object"

            return DetectionResult(
                boundingBox: originalBox,
                confidence: detection.confidence,
                classLabel: label
            )
        }
    }

    // NMS (Non-Maximum Suppression) を適用
    private func applyNMS(detections: [(box: CGRect, confidence: Float, classIndex: Int)], iouThreshold: Float) -> [(box: CGRect, confidence: Float, classIndex: Int)] {
        // 信頼度でソート（降順）
        let sorted = detections.sorted { $0.confidence > $1.confidence }
        var selected: [(box: CGRect, confidence: Float, classIndex: Int)] = []

        for detection in sorted {
            var shouldSelect = true

            for selectedDetection in selected {
                // 同じクラスの場合のみNMSを適用
                if detection.classIndex == selectedDetection.classIndex {
                    let iou = calculateIoU(detection.box, selectedDetection.box)
                    if iou > iouThreshold {
                        shouldSelect = false
                        break
                    }
                }
            }

            if shouldSelect {
                selected.append(detection)
            }
        }

        return selected
    }

    // IoU (Intersection over Union) を計算
    private func calculateIoU(_ box1: CGRect, _ box2: CGRect) -> Float {
        let intersection = box1.intersection(box2)
        if intersection.isNull {
            return 0
        }

        let intersectionArea = intersection.width * intersection.height
        let union = box1.width * box1.height + box2.width * box2.height - intersectionArea

        return Float(intersectionArea / union)
    }

    // 640x640のバウンディングボックスを元の画像サイズに変換
    private func convertBoxToOriginalImage(_ box: CGRect, modelSize: CGSize, originalSize: CGSize) -> CGRect {
        let originalAspectRatio = originalSize.width / originalSize.height
        let modelAspectRatio = modelSize.width / modelSize.height

        var scaleX: CGFloat
        var scaleY: CGFloat
        var offsetX: CGFloat = 0
        var offsetY: CGFloat = 0

        if originalAspectRatio > modelAspectRatio {
            // 横長画像: 幅を640に合わせた
            scaleX = originalSize.width / modelSize.width
            let scaledHeight = modelSize.width / originalAspectRatio
            scaleY = originalSize.height / scaledHeight
            offsetY = (modelSize.height - scaledHeight) / 2
        } else {
            // 縦長画像: 高さを640に合わせた
            scaleY = originalSize.height / modelSize.height
            let scaledWidth = modelSize.height * originalAspectRatio
            scaleX = originalSize.width / scaledWidth
            offsetX = (modelSize.width - scaledWidth) / 2
        }

        let originalX = (box.origin.x - offsetX) * scaleX
        let originalY = (box.origin.y - offsetY) * scaleY
        let originalWidth = box.width * scaleX
        let originalHeight = box.height * scaleY

        return CGRect(x: originalX, y: originalY, width: originalWidth, height: originalHeight)
    }

    func drawDetections(on image: UIImage) -> UIImage? {
        let imageSize = image.size
        let scale = image.scale

        // UIImageのスケールを考慮してコンテキストを作成
        UIGraphicsBeginImageContextWithOptions(imageSize, false, scale)
        defer { UIGraphicsEndImageContext() }

        guard let context = UIGraphicsGetCurrentContext() else { return nil }

        // 元の画像を描画（UIImageをそのまま描画）
        image.draw(in: CGRect(origin: .zero, size: imageSize))

        // バウンディングボックスを描画
        for detection in detections {
            // detectionsの座標はCGImageのピクセル座標なので、UIImageのポイント座標に変換
            let scaledBox = CGRect(
                x: detection.boundingBox.origin.x / scale,
                y: detection.boundingBox.origin.y / scale,
                width: detection.boundingBox.width / scale,
                height: detection.boundingBox.height / scale
            )

            // ボックスの描画
            context.setStrokeColor(UIColor.green.cgColor)
            context.setLineWidth(4.0 / scale)  // スケールを考慮した線幅
            context.stroke(scaledBox)

            // ラベルと信頼度の描画
            let text = String(format: "%@ %.0f%%", detection.classLabel, detection.confidence * 100)
            let fontSize: CGFloat = 14.0
            let attributes: [NSAttributedString.Key: Any] = [
                .font: UIFont.boldSystemFont(ofSize: fontSize),
                .foregroundColor: UIColor.white
            ]

            let textSize = text.size(withAttributes: attributes)
            let padding: CGFloat = 4
            let textRect = CGRect(
                x: scaledBox.origin.x,
                y: max(0, scaledBox.origin.y - textSize.height - padding * 2),
                width: textSize.width + padding * 2,
                height: textSize.height + padding * 2
            )

            // 背景を描画
            context.setFillColor(UIColor.green.withAlphaComponent(0.9).cgColor)
            context.fill(textRect)

            // テキストを描画
            let textDrawRect = CGRect(
                x: textRect.origin.x + padding,
                y: textRect.origin.y + padding,
                width: textSize.width,
                height: textSize.height
            )
            text.draw(in: textDrawRect, withAttributes: attributes)
        }

        return UIGraphicsGetImageFromCurrentImageContext()
    }
}
