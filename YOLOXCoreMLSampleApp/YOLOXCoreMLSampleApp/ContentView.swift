//
//  ContentView.swift
//  YOLOXCoreMLSampleApp
//
//  Created by Claude Code
//

import SwiftUI

struct ContentView: View {
    @StateObject private var detector = YOLOXDetector()
    @State private var selectedImage: UIImage?
    @State private var showingImagePicker = false

    var body: some View {
        NavigationView {
            VStack {
                // 検出結果が描画された画像、または元の画像を表示
                if let image = detector.detectedImage {
                    ScrollView([.horizontal, .vertical], showsIndicators: true) {
                        Image(uiImage: image)
                            .resizable()
                            .scaledToFit()
                            .frame(minWidth: 0, maxWidth: .infinity)
                    }
                } else if let image = selectedImage {
                    ScrollView([.horizontal, .vertical], showsIndicators: true) {
                        Image(uiImage: image)
                            .resizable()
                            .scaledToFit()
                            .frame(minWidth: 0, maxWidth: .infinity)
                    }
                } else {
                    VStack {
                        Image(systemName: "photo.on.rectangle.angled")
                            .font(.system(size: 100))
                            .foregroundColor(.gray)
                            .padding()

                        Text("画像を選択してください")
                            .font(.title2)
                            .foregroundColor(.gray)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                }

                if let errorMessage = detector.errorMessage {
                    Text(errorMessage)
                        .foregroundColor(.red)
                        .padding()
                        .background(Color.red.opacity(0.1))
                        .cornerRadius(8)
                        .padding()
                }

                if !detector.detections.isEmpty {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("検出結果: \(detector.detections.count)個")
                            .font(.headline)
                            .padding(.horizontal)

                        ScrollView {
                            VStack(alignment: .leading, spacing: 4) {
                                ForEach(detector.detections) { detection in
                                    HStack {
                                        Text(detection.classLabel)
                                            .font(.caption)
                                        Spacer()
                                        Text(String(format: "%.2f%%", detection.confidence * 100))
                                            .font(.caption)
                                            .foregroundColor(.secondary)
                                    }
                                    .padding(.horizontal)
                                }
                            }
                        }
                        .frame(maxHeight: 150)
                    }
                    .padding(.vertical)
                }

                Spacer()

                HStack(spacing: 20) {
                    Button(action: {
                        showingImagePicker = true
                    }) {
                        Label("画像を選択", systemImage: "photo.on.rectangle")
                            .font(.headline)
                            .foregroundColor(.white)
                            .frame(maxWidth: .infinity)
                            .padding()
                            .background(Color.blue)
                            .cornerRadius(10)
                    }

                    if selectedImage != nil {
                        Button(action: detectObjects) {
                            Label("検出実行", systemImage: "viewfinder")
                                .font(.headline)
                                .foregroundColor(.white)
                                .frame(maxWidth: .infinity)
                                .padding()
                                .background(detector.isProcessing ? Color.gray : Color.green)
                                .cornerRadius(10)
                        }
                        .disabled(detector.isProcessing)
                    }
                }
                .padding()
            }
            .navigationTitle("YOLOX Detector")
            .navigationBarTitleDisplayMode(.inline)
            .sheet(isPresented: $showingImagePicker) {
                ImagePicker(image: $selectedImage)
            }
            .onChange(of: selectedImage) { _ in
                // 新しい画像を選択したら、検出結果をリセット
                detector.detectedImage = nil
                detector.detections = []
                detector.errorMessage = nil
            }
        }
    }

    private func detectObjects() {
        guard let image = selectedImage else { return }
        // 推論を実行（完了時に自動的にdetectedImageが更新される）
        detector.detect(image: image)
    }
}

struct ContentView_Previews: PreviewProvider {
    static var previews: some View {
        ContentView()
    }
}
