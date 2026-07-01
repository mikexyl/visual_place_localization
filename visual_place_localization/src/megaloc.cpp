/// Copyright (C) 2026 Mitsubishi Electric Research Laboratories (MERL)
/// SPDX-License-Identifier: AGPL-3.0-or-later
///
/// @file megaloc.cpp
/// @brief Implements the MegaLoc visual place recognition backend.
/// @details Runs MegaLoc ONNX inference to compute global descriptors and
/// inserts them into a FAISS index for retrieval. Query and scoring functions
/// expose nearest-neighbor search and similarity evaluation for descriptor
/// matching. The implementation also performs optional GPU warm-up to stabilize
/// first inference latency.
/// @author Valter Piedade
/// @author Pedro Miraldo

// Standard C++ libraries
#include <stdexcept>

// Project includes
#include <inference_utils.hpp>
#include <megaloc.hpp>

// Third-party includes
#include <faiss/utils/distances.h>
#ifdef USE_GPU_DATABASE
#include <cuda_runtime_api.h>
#endif

namespace vpl {
namespace visual_place_recognition {
namespace megaloc {

/// @brief Constructs a MegaLoc inference wrapper.
/// @param pathToModel_ Path to the ONNX model file.
/// @param warmUpGpu_ Runs one dummy inference to warm up runtime resources.
MegaLoc::MegaLoc(
    const std::string& pathToModel_,
    const bool warmUpGpu_,
    const int cudaDeviceId_)
    : inference::InferenceSession(
          pathToModel_,
          "megaloc-inference",
          true,
          cudaDeviceId_) {

  // Set input tensor sizes
  _inputTensorsDimensions = {
      {1, 3, MegaLoc::_inputLongEdge, MegaLoc::_inputLongEdge}};

  // Set output tensor sizes
  _outputTensorsDimensions = {{1, MegaLoc::_descriptorSize}};

  // Warm up GPU if requested
  if (warmUpGpu_) __warm_up_gpu();
}

/// @brief Runs MegaLoc inference to create one global image descriptor.
/// @param inputImage_ Input image used for descriptor extraction.
/// @return Normalized MegaLoc descriptor vector.
std::vector<float> MegaLoc::run_inference(const Image& inputImage_) {

  // Preprocess the input image to create the input tensor for the ONNX model.
  const std::vector<float> inputTensor =
      inference::utils::preprocess_rgb_to_tensor(
          inputImage_,
          MegaLoc::_inputLongEdge,
          MegaLoc::_normalizeMean,
          MegaLoc::_normalizeStdDev);

  // Run inference
  std::vector<Ort::Value> onnxOutput = __run_model({inputTensor});

  // Output order:
  // [0] -> global image descriptor of size [1, 8448]
  return inference::utils::extract_normalized_descriptor(
      onnxOutput[0],
      MegaLoc::_descriptorSize);
}

/// @brief Warms up model execution by running one dummy inference call.
void MegaLoc::__warm_up_gpu() {
  // Create a dummy input tensor with the correct size for the ONNX model.
  std::vector<float> dummyInput(
      static_cast<size_t>(
          3 * MegaLoc::_inputLongEdge * MegaLoc::_inputLongEdge),
      0.0F);
  // Run inference with the dummy input. Output is ignored
  std::vector<std::vector<float>> onnxInput = {dummyInput};
  std::ignore = __run_model(onnxInput);
  return;
}

/// @brief Runs MegaLoc inference and validates the produced descriptor.
/// @param megaloc_ Shared inference model instance.
/// @param image_ Input image.
/// @param descriptor_ Output descriptor produced by inference.
/// @throw std::runtime_error If inference returns an empty descriptor.
void run_inference(
    const MegaLoc::shared_ptr megaloc_,
    const Image& image_,
    std::vector<float>& descriptor_) {
  descriptor_ = megaloc_->run_inference(image_);
  if (descriptor_.empty())
    throw std::runtime_error(
        "[vpl::visual_place_recognition::megaloc] Invalid descriptor format "
        "returned by inference.");
  return;
}

}  // namespace megaloc

using megaloc::MegaLoc;

namespace {
static constexpr size_t kFaissGpuTempMemoryBytes = 64ULL * 1024ULL * 1024ULL;
}

/// @brief Constructs the MegaLoc visual place recognition backend.
/// @param onnxModelPath_ Path to the MegaLoc ONNX model file.
MegaLocVisualPlaceRecognition::MegaLocVisualPlaceRecognition(
    const std::string& onnxModelPath_,
    const int cudaDeviceId_) {

  // Create inference model
  const bool warmUpGpu = true;
  _inferenceModel =
      MegaLoc::make_unique(onnxModelPath_, warmUpGpu, cudaDeviceId_);

  // Initialize database with the size of the descriptors
#ifdef USE_GPU_DATABASE
  faiss::gpu::GpuIndexFlatConfig config;
  config.device = cudaDeviceId_;
  _gpu_resources = std::make_shared<faiss::gpu::StandardGpuResources>();
  _gpu_resources->setTempMemory(kFaissGpuTempMemoryBytes);
  _database = std::make_shared<faiss::gpu::GpuIndexFlatIP>(
      _gpu_resources.get(),
      MegaLoc::_descriptorSize,
      config);
#else
  _database = std::make_shared<faiss::IndexFlatIP>(MegaLoc::_descriptorSize);
#endif
  return;
}

/// @brief Queries nearest descriptors for a MegaLoc query vector.
/// @param keyframeId_ Query keyframe ID used to filter self-matches.
/// @param descriptor_ Query MegaLoc descriptor.
/// @param topNearestNeighbors_ Requested number of nearest neighbors.
/// @return Map from matched keyframe ID to inner-product similarity score.
query_results MegaLocVisualPlaceRecognition::query_database(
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

/// @brief Computes inner-product similarity between two MegaLoc descriptors.
/// @param descriptor1_ First descriptor.
/// @param descriptor2_ Second descriptor.
/// @return Inner-product score (higher is better).
double MegaLocVisualPlaceRecognition::compute_similarity_score(
    const std::vector<float>& descriptor1_,
    const std::vector<float>& descriptor2_) {

  const float* d1 = descriptor1_.data();
  const float* d2 = descriptor2_.data();
  const size_t total = static_cast<size_t>(descriptor1_.size());

  // Score is the inner product of both descriptors
  float innerProduct = faiss::fvec_inner_product(d1, d2, total);
  return static_cast<double>(innerProduct);
}

/// @brief Computes an aggregate MegaLoc score against multiple descriptors.
/// @param descriptor_ Query descriptor.
/// @param otherDescriptors_ Candidate descriptors to compare against.
/// @param factor_ Scaling factor applied to the selected score.
/// @return Best (largest) pairwise score multiplied by `factor_`.
double MegaLocVisualPlaceRecognition::compute_similarity_score(
    const std::vector<float>& descriptor_,
    const std::vector<std::vector<float>>& otherDescriptors_,
    const double factor_) {

  // With MegaLocVisualPlaceRecognition, lower score is worst.
  // We want the worst score from the input descriptors.
  double similarityScore = std::numeric_limits<double>::min();

  for (const std::vector<float>& other : otherDescriptors_) {
    double score = this->compute_similarity_score(descriptor_, other);

    if (score > similarityScore) similarityScore = score;
  }
  return similarityScore * factor_;
}

/// @brief Destroys the MegaLoc backend and releases owned resources.
MegaLocVisualPlaceRecognition::~MegaLocVisualPlaceRecognition() {
  this->shutdown();
}

/// @brief Explicitly releases MegaLoc backend resources in a safe order.
void MegaLocVisualPlaceRecognition::shutdown() noexcept {
  if (_is_shutdown) return;

  _is_shutdown = true;
#ifdef USE_GPU_DATABASE
  _database.reset();
  _gpu_resources.reset();
#else
  _database.reset();
#endif

  if (_inferenceModel) _inferenceModel->shutdown();
  _inferenceModel.reset();
}

}  // namespace visual_place_recognition
}  // namespace vpl
