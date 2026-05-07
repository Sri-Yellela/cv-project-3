// File: object_recognition.cpp
// Author: Sri Yellela
// Purpose: 2D object recognition using thresholding, segmentation, feature extraction, and nearest neighbor classification.
// System: Windows 10, Visual Studio 2022, C++17, OpenCV 4.x

#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>

using namespace std;
using namespace cv;

// --- Function to compute features for a region (simple features: aspect ratio and percent fill)
vector<float> computeFeatures(const Mat& img, const Mat& labelImg, int label) {
    // Create mask for this region
    Mat mask = (labelImg == label);

    // Bounding box
    Rect bbox = boundingRect(mask);

    // Crop object
    Mat object = img(bbox);

    // Compute percent filled
    float area = countNonZero(mask(bbox));
    float bboxArea = bbox.width * bbox.height;
    float percentFilled = area / bboxArea;

    // Compute aspect ratio
    float aspectRatio = static_cast<float>(bbox.width) / bbox.height;

    // Return feature vector
    return { percentFilled, aspectRatio };
}

// --- Function to save feature vector + label to CSV file
void saveFeatures(const vector<float>& features, const string& label) {
    ofstream fout("features.csv", ios::app);
    for (size_t i = 0; i < features.size(); i++) {
        fout << features[i];
        if (i != features.size() - 1) fout << ",";
    }
    fout << "," << label << endl;
}

int main() {
    // Open webcam
    VideoCapture cap(0, cv::CAP_DSHOW);
    if (!cap.isOpened()) {
        cerr << "Error: Could not open webcam.\n";
        return -1;
    }

    cout << "Press 'n' to save a feature and label.\nPress 'q' to quit.\n";

    while (true) {
        Mat frame;
        cap >> frame;
        if (frame.empty()) break;

        // Convert to grayscale
        Mat gray;
        cvtColor(frame, gray, COLOR_BGR2GRAY);

        // Apply Gaussian blur
        GaussianBlur(gray, gray, Size(5, 5), 0);

        // Simple fixed threshold (you can adjust value)
        Mat binary;
        threshold(gray, binary, 100, 255, THRESH_BINARY_INV);

        // Morphological cleanup
        Mat morph;
        morphologyEx(binary, morph, MORPH_OPEN, getStructuringElement(MORPH_RECT, Size(5, 5)));

        // Connected components
        Mat labels;
        int numLabels = connectedComponents(morph, labels);

        // Draw regions
        Mat output = frame.clone();
        RNG rng(12345);
        for (int lbl = 1; lbl < numLabels; lbl++) {
            Mat mask = (labels == lbl);
            Scalar color = Scalar(rng.uniform(0, 255), rng.uniform(0, 255), rng.uniform(0, 255));
            output.setTo(color, mask);
        }

        // Show images
        imshow("Original", frame);
        imshow("Thresholded", binary);
        imshow("Regions", output);

        // Handle keypress
        char key = (char)waitKey(30);
        if (key == 'q') break;
        else if (key == 'n') {
            cout << "Saving features... Enter label: ";
            string label;
            cin >> label;

            vector<float> features;
            for (int lbl = 1; lbl < numLabels; lbl++) {
                vector<float> feat = computeFeatures(morph, labels, lbl);
                if (!feat.empty()) {
                    features = feat;
                    break;
                }
            }

            if (!features.empty()) {
                saveFeatures(features, label);
                cout << "Saved features for " << label << endl;
            }
        }
    }

    cap.release();
    destroyAllWindows();
    return 0;
}
