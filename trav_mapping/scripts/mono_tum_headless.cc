// Minimal ORB-SLAM3 monocular runner that disables the Pangolin viewer.
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <unistd.h>
#include <vector>

#include <opencv2/core/core.hpp>

#include <System.h>

using namespace std;

static void LoadImages(const string &rgb_file,
                       vector<string> &image_filenames,
                       vector<double> &timestamps) {
    ifstream f(rgb_file.c_str());
    if (!f.is_open()) {
        throw runtime_error("Failed to open " + rgb_file);
    }

    string line;
    while (getline(f, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        stringstream ss(line);
        double t = 0.0;
        string rel_path;
        if (!(ss >> t >> rel_path)) {
            continue;
        }
        timestamps.push_back(t);
        image_filenames.push_back(rel_path);
    }
}

int main(int argc, char **argv) {
    if (argc != 5) {
        cerr << "\nUsage: ./mono_tum_headless path_to_vocabulary path_to_settings "
             << "path_to_sequence output_keyframe_trajectory\n";
        return 1;
    }

    vector<string> image_filenames;
    vector<double> timestamps;
    const string sequence_dir = argv[3];
    LoadImages(sequence_dir + "/rgb.txt", image_filenames, timestamps);

    const int nImages = static_cast<int>(image_filenames.size());
    if (nImages == 0) {
        cerr << "No images found in " << sequence_dir << "/rgb.txt\n";
        return 1;
    }

    ORB_SLAM3::System SLAM(argv[1], argv[2], ORB_SLAM3::System::MONOCULAR, false);
    const float imageScale = SLAM.GetImageScale();

    vector<float> track_times(nImages);

    cout << "\n-------\n";
    cout << "Start processing sequence ...\n";
    cout << "Images in the sequence: " << nImages << "\n\n";

    cv::Mat im;
    for (int ni = 0; ni < nImages; ++ni) {
        im = cv::imread(sequence_dir + "/" + image_filenames[ni], cv::IMREAD_UNCHANGED);
        const double tframe = timestamps[ni];
        if (im.empty()) {
            cerr << "\nFailed to load image at: " << sequence_dir << "/" << image_filenames[ni] << "\n";
            return 1;
        }

        if (imageScale != 1.f) {
            const int width = static_cast<int>(im.cols * imageScale);
            const int height = static_cast<int>(im.rows * imageScale);
            cv::resize(im, im, cv::Size(width, height));
        }

        const auto t1 = std::chrono::steady_clock::now();
        SLAM.TrackMonocular(im, tframe);
        const auto t2 = std::chrono::steady_clock::now();

        const double ttrack = std::chrono::duration_cast<std::chrono::duration<double>>(t2 - t1).count();
        track_times[ni] = static_cast<float>(ttrack);

        double T = 0.0;
        if (ni < nImages - 1) {
            T = timestamps[ni + 1] - tframe;
        } else if (ni > 0) {
            T = tframe - timestamps[ni - 1];
        }

        if (ttrack < T) {
            usleep(static_cast<useconds_t>((T - ttrack) * 1e6));
        }
    }

    SLAM.Shutdown();

    sort(track_times.begin(), track_times.end());
    float total_time = 0.0f;
    for (float t : track_times) {
        total_time += t;
    }

    cout << "-------\n\n";
    cout << "median tracking time: " << track_times[nImages / 2] << "\n";
    cout << "mean tracking time: " << total_time / nImages << "\n";

    SLAM.SaveKeyFrameTrajectoryTUM(argv[4]);
    cout << "Saved keyframe trajectory to " << argv[4] << "\n";
    return 0;
}
