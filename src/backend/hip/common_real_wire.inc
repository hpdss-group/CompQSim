// Included inside real_codec after mark_real_dither and the existing wire declarations.
// Both spellings use the Real carrier: 16 chunks of 4096 one-component words,
// a 48-byte header/directory, the same rebased dither keys and optional FP32 gain.
// The stock alternative uses the general PFPL BIT/RZE transform and encoder.
struct SharedWireConfig {
  bool active, force_general;
};

inline SharedWireConfig shared_wire_config() {
  static const auto config=[] {
    const bool active=enabled("COMPQSIM_PROOF_SHARED_QUANT");
    const auto* requested=std::getenv("COMPQSIM_PROOF_SHARED_QUANT_WIRE");
    if (active && requested && std::strcmp(requested,"auto") && std::strcmp(requested,"general"))
      throw std::invalid_argument("compqsim: shared wire must be auto or general");
    const bool force_general=active && requested && std::strcmp(requested,"general")==0;
    return SharedWireConfig{active,force_general};
  }();
  return config;
}
