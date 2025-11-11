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

    // クリック可能な要素のクラスラベル（実際のモデルに合わせて調整してください）
    private let classLabels = ["clickable_element"]

    init() {
        setupModel()
    }

    private func setupModel() {
        do {
            // モデルの読み込み
            guard let modelURL = Bundle.main.url(forResource: "veilmind_yolox_s", withExtension: "mlpackage") else {
                errorMessage = "モデルファイルが見つかりません"
                return
            }

            let compiledURL = try MLModel.compileModel(at: modelURL)
            let mlModel = try MLModel(contentsOf: compiledURL)

            // Visionフレームワークで使用できるようにラップ
            model = try VNCoreMLModel(for: mlModel)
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

        isProcessing = true
        detections = []
        errorMessage = nil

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
                        // Vision座標系（左下原点）からUIKit座標系（左上原点）に変換
                        let boundingBox = self.convertBoundingBox(observation.boundingBox,
                                                                   imageSize: CGSize(width: cgImage.width,
                                                                                   height: cgImage.height))

                        let label = observation.labels.first?.identifier ?? "clickable_element"

                        return DetectionResult(
                            boundingBox: boundingBox,
                            confidence: observation.confidence,
                            classLabel: label
                        )
                    }
            }
        }

        request.imageCropAndScaleOption = .scaleFill

        // リクエストの実行
        let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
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

    private func convertBoundingBox(_ visionRect: CGRect, imageSize: CGSize) -> CGRect {
        // Vision座標系（正規化された座標、左下原点）からピクセル座標系（左上原点）に変換
        let x = visionRect.origin.x * imageSize.width
        let y = (1 - visionRect.origin.y - visionRect.height) * imageSize.height
        let width = visionRect.width * imageSize.width
        let height = visionRect.height * imageSize.height

        return CGRect(x: x, y: y, width: width, height: height)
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
