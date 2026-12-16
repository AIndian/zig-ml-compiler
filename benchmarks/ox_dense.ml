(* Comparison only. Native OxCaml on x86-64 with AVX2, one fused 16x128x128 layer.
   All offsets below are byte offsets into fixed-size, row-major FP32 buffers. *)
module F = Stdlib_stable.Float32
external now : unit -> int = "bench_monotonic_ns" [@@noalloc]
external load : bytes -> int -> float32x8# = "%caml_bytes_getu256u#"
external store : bytes -> int -> float32x8# -> unit = "%caml_bytes_setu256u#"
external low : float32 -> float32x4# = "" "caml_float32x4_low_of_float32"
  [@@noalloc] [@@unboxed] [@@builtin]
external broadcast : float32x4# -> float32x8# = "" "caml_avx_vec256_broadcast_32"
  [@@noalloc] [@@builtin]
external add : float32x8# -> float32x8# -> float32x8# = "" "caml_avx_float32x8_add"
  [@@noalloc] [@@builtin]
external mul : float32x8# -> float32x8# -> float32x8# = "" "caml_avx_float32x8_mul"
  [@@noalloc] [@@builtin]
external relu_max : float32x8# -> float32x8# -> float32x8# = "" "caml_avx_float32x8_max"
  [@@noalloc] [@@builtin]

let m = 16
let k = 128
let n = 128

let[@inline never] run x params y =
  let zero = broadcast (low 0.s) in
  for row = 0 to m - 1 do
    for block = 0 to n / 8 - 1 do
      let col = block * 8 in
      let rec dot p sum =
        if p = k then sum
        else
          let a = broadcast (low (F.Bytes.unsafe_get x ~pos:(4 * (row * k + p)))) in
          let b = load params (4 * (p * n + col)) in
          dot (p + 1) (add sum (mul a b))
      in
      let sum = dot 0 zero in
      let bias = load params (4 * (k * n + col)) in
      store y (4 * (row * n + col)) (relu_max (add sum bias) zero)
    done
  done

let fill a modulus offset divisor =
  for i = 0 to Bytes.length a / 4 - 1 do
    F.Bytes.unsafe_set a ~pos:(4 * i)
      (F.of_float (float_of_int (i mod modulus - offset) /. divisor))
  done

let () =
  let x = Bytes.create (4 * m * k) in
  let params = Bytes.create (4 * (k * n + n)) in
  let y = Bytes.create (4 * m * n) in
  let samples = Array.make 1000 0 in
  let start = now () in
  fill x 31 15 16.;
  fill params 17 8 64.;
  let prepared = now () in
  run x params y;
  let first = now () - prepared in
  for _ = 1 to 20 do run x params y done;
  for i = 0 to Array.length samples - 1 do
    let before = now () in
    run x params y;
    samples.(i) <- now () - before
  done;
  Printf.printf {|{"shape":[16,128,128],"lanes":8,"seed":0,"precision":"f32","threads":1,"placement":"host","warmups":20,"buffer_bytes":%d,"preparation_ns":%d,"first_ns":%d,"samples_ns":[|}
    (Bytes.length x + Bytes.length params + Bytes.length y) (prepared - start) first;
  Array.iteri (fun i t -> Printf.printf "%s%d" (if i = 0 then "" else ",") t) samples;
  Printf.printf "],\"output\":[";
  for i = 0 to m * n - 1 do
    let v = F.to_float (F.Bytes.unsafe_get y ~pos:(4 * i)) in
    Printf.printf "%s%.17g" (if i = 0 then "" else ",") v
  done;
  print_endline "]}"
