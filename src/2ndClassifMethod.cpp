// File: 2ndClassifMethod.cpp 
// Author: Sri Yellela
// Purpose: Second classification using K-Nearest Neighbors (K=3) with database loaded from CSV
// System: Windows 10, Visual Studio 2022, C++17, OpenCV 4.x

#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <cmath>
#include <map>
#include <cstdlib>
#include <ctime>
#include <algorithm>
// This code implements a simple binary image processing and region classification using KNN.
// It applies a threshold to a binary image, labels connected regions, and classifies them using KNN.
// The binary image is represented as a 2D array, and regions are identified based on connectivity.
// The KNN classification is based on the centroid of the regions and their areas.
// The code is structured to be self-contained and does not rely on external libraries for image processing.

using namespace std;
using namespace cv;

// Load feature database
vector<pair<vector<float>, string>> loadDatabase(const string& filename) {
    vector<pair<vector<float>, string>> db;
    ifstream fin(filename);
    string line;
    while (getline(fin, line)) {
        stringstream ss(line);
        string item;
        vector<float> features;
        while (getline(ss, item, ',')) {
            try {
                features.push_back(stof(item));
            }
            catch (...) {
                features.pop_back();
                db.emplace_back(features, item);
                break;
            }
        }
    }
    return db;
}

// Compute Euclidean distance
float computeDistance(const vector<float>& f1, const vector<float>& f2) {
    if (f1.size() != f2.size()) return FLT_MAX;
    float dist = 0.0f;
    for (size_t i = 0; i < f1.size(); ++i) {
        dist += (f1[i] - f2[i]) * (f1[i] - f2[i]);
    }
    return sqrt(dist);
}

int main() {
    VideoCapture cap(0, cv::CAP_DSHOW);  // Use DirectShow backend
    if (!cap.isOpened()) {
        cerr << "Cannot open webcam." << endl;
        return -1;
    }

    auto database = loadDatabase("features.csv");
    if (database.empty()) {
        cerr << "Database empty! Train objects first." << endl;
        return -1;
    }

    const int minArea = 2000;         // Minimum blob area to consider
    const float maxAcceptableDist = 0.5;  // Max distance to accept as "good match"

    namedWindow("Real-Time Object Recognition", WINDOW_NORMAL);

    while (true) {
        Mat frame;
        cap >> frame;
        if (frame.empty()) break;

        Mat gray, thresh;
        cvtColor(frame, gray, COLOR_BGR2GRAY);

        // Threshold
        threshold(gray, thresh, 0, 255, THRESH_BINARY_INV + THRESH_OTSU);

        // Morphological cleaning
        Mat morph;
        morphologyEx(thresh, morph, MORPH_OPEN, Mat::ones(5, 5, CV_8U));

        // Connected Components
        Mat labels, stats, centroids;
        int nLabels = connectedComponentsWithStats(morph, labels, stats, centroids, 8);

        Mat output = frame.clone();

        for (int lbl = 1; lbl < nLabels; ++lbl) {
            int area = stats.at<int>(lbl, CC_STAT_AREA);
            if (area < minArea) continue;  // Skip tiny noise regions

            // Extract features
            int left = stats.at<int>(lbl, CC_STAT_LEFT);
            int top = stats.at<int>(lbl, CC_STAT_TOP);
            int width = stats.at<int>(lbl, CC_STAT_WIDTH);
            int height = stats.at<int>(lbl, CC_STAT_HEIGHT);
            float percentFilled = static_cast<float>(area) / (width * height);
            float aspectRatio = static_cast<float>(width) / (height + 1e-5f); // Avoid divide by zero

            vector<float> testFeature = { percentFilled, aspectRatio };

            // Nearest neighbor search
            string bestLabel = "Unknown";
            float bestDistance = FLT_MAX;
            for (auto& entry : database) {
                float dist = computeDistance(testFeature, entry.first);
                if (dist < bestDistance) {
                    bestDistance = dist;
                    bestLabel = entry.second;
                }
            }

            if (bestDistance > maxAcceptableDist) {
                bestLabel = "Unknown"; // Reject bad matches
            }

            // Draw bounding box and label
            rectangle(output, Point(left, top), Point(left + width, top + height), Scalar(0, 255, 0), 2);
            putText(output, bestLabel, Point(left, top - 10), FONT_HERSHEY_SIMPLEX, 0.7, Scalar(255, 0, 0), 2);
        }

        imshow("Real-Time Object Recognition", output);

        if (waitKey(10) == 27) break;  // ESC to quit
    }

    cap.release();
    destroyAllWindows();
    return 0;
}

