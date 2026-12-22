//! Validates that the WGSL shaders parse and validate. Runs without a GPU.

fn validate(src: &str) {
    let mut frontend = naga::front::wgsl::Frontend::new();
    let module = frontend.parse(src).expect("WGSL parse failed");
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator.validate(&module).expect("WGSL validation failed");
}

#[test]
fn preview_shader_compiles() {
    validate(include_str!("../src/preview/shader.wgsl"));
}

#[test]
fn farneback_shader_compiles() {
    validate(include_str!("../src/flow/gpu/farneback.wgsl"));
}
