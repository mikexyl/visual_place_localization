/// Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
/// SPDX-License-Identifier: AGPL-3.0-or-later
///
/// @file bow.cpp
/// @brief Implements the Bag-of-Words visual place recognition backend.
/// @details Loads and applies the OpenCV BoW vocabulary to generate global
/// descriptors from local features. The backend stores descriptors in a FAISS
/// index and answers nearest-neighbor queries for loop candidates. Similarity
/// helpers expose both pairwise and set-based score evaluation.
/// @author Valter Piedade
/// @author Pedro Miraldo

#if WITH_BOW

// Standard C++ libraries
#include <cstring>
#include <stdexcept>

// Project includes
#include <bow.hpp>

// Third-party includes
#include <faiss/utils/distances.h>

namespace vpl {
namespace visual_place_recognition {
namespace bow {

/// @brief Constructs a BoW extractor with a pre-trained vocabulary.
/// @param vocabularyPath_ Path to the serialized OpenCV vocabulary.
/// @throw std::runtime_error If the vocabulary file cannot be opened.
BagOfWords::BagOfWords(const std::string& vocabularyPath_) {

  // Initialize the cv::BOWImgDescriptorExtractor
  _bowExtractor = std::make_unique<cv::BOWImgDescriptorExtractor>(
      cv::DescriptorMatcher::create("BruteForce"));

  // load vocabulary
  cv::FileStorage fs(vocabularyPath_, cv::FileStorage::READ);
  if (!fs.isOpened())
    throw std::runtime_error("Failed to open vocabulary: " + vocabularyPath_);

  cv::Mat vocabulary;
  fs["vocabulary"] >> vocabulary;
  fs.release();
  _bowExtractor->setVocabulary(vocabulary);
  return;
}

/// @brief Computes a BoW descriptor from local feature descriptors.
/// @param descriptors_ Local descriptors extracted from one image.
/// @return BoW descriptor vector.
std::vector<float> BagOfWords::compute_bow(
    const std::vector<std::vector<float>>& descriptors_) {

  // Convert descriptors vector to matrix
  const size_t numberOfDescriptors = descriptors_.size();
  const size_t sizeOfDescriptor = descriptors_[0].size();

  cv::Mat descriptorsMat(numberOfDescriptors, sizeOfDescriptor, CV_32F);

  for (size_t i = 0; i < numberOfDescriptors; ++i)
    for (size_t j = 0; j < sizeOfDescriptor; ++j)
      descriptorsMat.at<float>(i, j) = descriptors_[i][j];

  // Compute visual descriptor (word)
  cv::Mat word;
  _bowExtractor->compute(descriptorsMat, word);

  // Convert word to std::vector<float>
  std::vector<float> wordVector(word.cols);
  std::memcpy(
      wordVector.data(),
      word.ptr<float>(),
      wordVector.size() * sizeof(float));
  return wordVector;
}

}  // namespace bow

using bow::BagOfWords;

namespace {
static constexpr size_t kFaissGpuTempMemoryBytes = 64ULL * 1024ULL * 1024ULL;
}

/// @brief Constructs the BoW visual place recognition backend.
/// @param vocabularyPath_ Path to the serialized OpenCV vocabulary.
BowVisualPlaceRecognition::BowVisualPlaceRecognition(
    const std::string& vocabularyPath_,
    const int cudaDeviceId_) {

  // create BoW object
  _bow = bow::BagOfWords::make_unique(vocabularyPath_);

  // Initialize database with the size of the descriptors
#ifdef USE_GPU_DATABASE
  faiss::gpu::GpuIndexFlatConfig config;
  config.device = cudaDeviceId_;
  _gpu_resources = std::make_shared<faiss::gpu::StandardGpuResources>();
  _gpu_resources->setTempMemory(kFaissGpuTempMemoryBytes);
  _database = std::make_shared<faiss::gpu::GpuIndexFlatL2>(
      _gpu_resources.get(),
      BagOfWords::_descriptorSize,
      config);
#else
  _database = std::make_shared<faiss::IndexFlatL2>(BagOfWords::_descriptorSize);
#endif
  return;
}

/// @brief Queries nearest descriptors for a BoW query vector.
/// @param keyframeId_ Query keyframe ID used to filter self-matches.
/// @param descriptor_ Query BoW descriptor.
/// @param topNearestNeighbors_ Requested number of nearest neighbors.
/// @return Map from matched keyframe ID to squared-L2 distance.
query_results BowVisualPlaceRecognition::query_database(
    const uint32_t keyframeId_,
    const std::vector<float>& descriptor_,
    const int topNearestNeighbors_) {

  std::vector<faiss::idx_t> indices(topNearestNeighbors_);
  std::vector<float> distances(topNearestNeighbors_);

  // We search for topNearestNeighbors, unless we have less than that
  // amount of descriptors added
  const int nearestNeighbors = (_database->ntotal < topNearestNeighbors_)
                                   ? _database->ntotal
                                   : topNearestNeighbors_;

  if (nearestNeighbors <= 0) return {};

  // Search the query vector
  _database->search(
      1,
      descriptor_.data(),
      nearestNeighbors,
      distances.data(),
      indices.data());

  query_results results;
  for (int i = 0; i < nearestNeighbors; ++i) {
    // The keyframe that represents the query descriptor might be in the
    // database. We check that and ignore its result.
    if (static_cast<uint32_t>(indices[i]) == keyframeId_) continue;
    uint32_t id = static_cast<uint32_t>(indices[i]);
    results[id] = static_cast<double>(distances[i]);
  }
  return results;
}

/// @brief Computes squared-L2 similarity between two BoW descriptors.
/// @param descriptor1_ First descriptor.
/// @param descriptor2_ Second descriptor.
/// @return Squared-L2 distance score (lower is better).
double BowVisualPlaceRecognition::compute_similarity_score(
    const std::vector<float>& descriptor1_,
    const std::vector<float>& descriptor2_) {

  const float* d1 = descriptor1_.data();
  const float* d2 = descriptor2_.data();
  const size_t total = static_cast<size_t>(descriptor1_.size());

  // faiss::IndexFlatL2 uses the L2 squared score
  float squaredL2 = faiss::fvec_L2sqr(d1, d2, total);
  return static_cast<double>(squaredL2);
}

/// @brief Computes an aggregate BoW score against multiple descriptors.
/// @param descriptor_ Query descriptor.
/// @param otherDescriptors_ Candidate descriptors to compare against.
/// @param factor_ Normalization factor applied to the selected score.
/// @return Worst (largest) pairwise score divided by `factor_`.
double BowVisualPlaceRecognition::compute_similarity_score(
    const std::vector<float>& descriptor_,
    const std::vector<std::vector<float>>& otherDescriptors_,
    const double factor_) {

  // With BowVisualPlaceRecognition, higher score is worst.
  // We want the worst score from the input descriptors.
  double similarityScore = 0.0;

  for (const std::vector<float>& other : otherDescriptors_) {
    const double score = this->compute_similarity_score(descriptor_, other);

    if (score > similarityScore) similarityScore = score;
  }
  return similarityScore / factor_;
}

/// @brief Destroys the BoW backend and releases owned resources.
BowVisualPlaceRecognition::~BowVisualPlaceRecognition() {
  this->shutdown();
}

/// @brief Explicitly releases BoW backend resources in a safe order.
void BowVisualPlaceRecognition::shutdown() noexcept {
  if (_is_shutdown) return;

  _is_shutdown = true;

#ifdef USE_GPU_DATABASE
  _database.reset();
  _gpu_resources.reset();
#else
  _database.reset();
#endif

  _bow.reset();
}

}  // namespace visual_place_recognition
}  // namespace vpl

#endif  // WITH_BOW
