//
//  YOLOXDetector.swift
//  YOLOXCoreMLSampleApp
//
//  Created by Claude Code
//

import UIKit
import CoreML
import Vision
import CoreImage

class YOLOXDetector: ObservableObject {
    @Published var detections: [DetectionResult] = []
    @Published var isProcessing = false
    @Published var errorMessage: String?

    private var model: VNCoreMLModel?
    private let confidenceThreshold: Float = 0.25
    private let iouThreshold: Float = 0.45

    // YOLOXモデルの入力サイズ（学習時のサイズ）
    private let modelInputSize = CGSize(width: 640, height: 640)

    // クリック可能な要素のクラスラベル（実際のモデルに合わせて調整してください）
    private let classLabels = ["clickable_element"]

    // 元の画像サイズを保存（座標変換用）
    private var originalImageSize: CGSize = .zero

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

            // Visionフレームワークで使用できるようにラップ
            model = try VNCoreMLModel(for: loadedModel)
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

        // 元の画像サイズを保存
        originalImageSize = CGSize(width: cgImage.width, height: cgImage.height)

        isProcessing = true
        detections = []
        errorMessage = nil

        // 画像を640x640にリサイズ
        guard let resizedImage = resizeImage(cgImage, to: modelInputSize) else {
            errorMessage = "画像のリサイズに失敗しました"
            isProcessing = false
            return
        }

        // Vision リクエストの作成
        let request = VNCoreMLRequest(model: model) { [weak self] request, error in
            guard let self = self else { return }

            DispatchQueue.main.async {
                self.isProcessing = false

                if let error = error {
                    self.errorMessage = "検出エラー: \(error.localizedDescription)"
                    return
                }

                guard let results = request.results as? [VNRecognizedObjectObservation] else {
                    self.errorMessage = "結果の取得に失敗しました"
                    return
                }

                // 検出結果を処理
                self.detections = results
                    .filter { $0.confidence >= self.confidenceThreshold }
                    .map { observation in
                        // Vision座標系（左下原点、正規化座標）から元の画像のピクセル座標系（左上原点）に変換
                        // ステップ1: Vision座標 (0-1) → 640x640ピクセル座標
                        // ステップ2: 640x640ピクセル座標 → 元の画像サイズのピクセル座標
                        let boundingBox = self.convertBoundingBoxToOriginalImage(
                            observation.boundingBox,
                            modelSize: self.modelInputSize,
                            originalSize: self.originalImageSize
                        )

                        let label = observation.labels.first?.identifier ?? "clickable_element"

                        return DetectionResult(
                            boundingBox: boundingBox,
                            confidence: observation.confidence,
                            classLabel: label
                        )
                    }
            }
        }

        // 画像のリサイズとクロップを無効化（既に640x640にリサイズ済み）
        request.imageCropAndScaleOption = .scaleFit

        // リクエストの実行（リサイズ済み画像を使用）
        let handler = VNImageRequestHandler(cgImage: resizedImage, options: [:])
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                try handler.perform([request])
            } catch {
                DispatchQueue.main.async {
                    self.isProcessing = false
                    self.errorMessage = "検出の実行に失敗しました: \(error.localizedDescription)"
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

    // Vision座標系（正規化座標、左下原点）から元の画像のピクセル座標系（左上原点）に変換
    private func convertBoundingBoxToOriginalImage(_ visionRect: CGRect, modelSize: CGSize, originalSize: CGSize) -> CGRect {
        // ステップ1: Vision正規化座標（0-1）をモデル入力サイズ（640x640）のピクセル座標に変換
        // Vision座標は左下原点なので、Y座標を反転
        let modelX = visionRect.origin.x * modelSize.width
        let modelY = (1 - visionRect.origin.y - visionRect.height) * modelSize.height
        let modelWidth = visionRect.width * modelSize.width
        let modelHeight = visionRect.height * modelSize.height

        // ステップ2: 640x640のピクセル座標を元の画像サイズのピクセル座標に変換
        // リサイズ時のアスペクト比とレターボックスを考慮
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

        // レターボックスのオフセットを考慮して座標を変換
        let originalX = (modelX - offsetX) * scaleX
        let originalY = (modelY - offsetY) * scaleY
        let originalWidth = modelWidth * scaleX
        let originalHeight = modelHeight * scaleY

        return CGRect(x: originalX, y: originalY, width: originalWidth, height: originalHeight)
    }

    func drawDetections(on image: UIImage) -> UIImage? {
        guard let cgImage = image.cgImage else { return nil }

        let imageSize = CGSize(width: cgImage.width, height: cgImage.height)

        UIGraphicsBeginImageContextWithOptions(imageSize, false, 1.0)
        defer { UIGraphicsEndImageContext() }

        guard let context = UIGraphicsGetCurrentContext() else { return nil }

        // 画像を描画
        context.draw(cgImage, in: CGRect(origin: .zero, size: imageSize))

        // バウンディングボックスを描画
        for detection in detections {
            // ボックスの描画
            context.setStrokeColor(UIColor.green.cgColor)
            context.setLineWidth(3.0)
            context.stroke(detection.boundingBox)

            // ラベルと信頼度の描画
            let text = String(format: "%@ %.2f", detection.classLabel, detection.confidence)
            let attributes: [NSAttributedString.Key: Any] = [
                .font: UIFont.boldSystemFont(ofSize: 16),
                .foregroundColor: UIColor.white,
                .backgroundColor: UIColor.green.withAlphaComponent(0.8)
            ]

            let textSize = text.size(withAttributes: attributes)
            let textRect = CGRect(
                x: detection.boundingBox.origin.x,
                y: detection.boundingBox.origin.y - textSize.height - 2,
                width: textSize.width + 8,
                height: textSize.height + 4
            )

            context.setFillColor(UIColor.green.withAlphaComponent(0.8).cgColor)
            context.fill(textRect)

            let textDrawRect = CGRect(
                x: textRect.origin.x + 4,
                y: textRect.origin.y + 2,
                width: textSize.width,
                height: textSize.height
            )
            text.draw(in: textDrawRect, withAttributes: attributes)
        }

        return UIGraphicsGetImageFromCurrentImageContext()
    }
}
