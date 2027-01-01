# The following variables need to be defined before `include`-ing this file:
# `testset_name_suffix`
# `n_values`
# `k_values`
# `m_values`
function test_complex(
  ::Type{TE},
  m_values,
  k_values,
  n_values,
  testset_name_suffix
) where {TE}
  T = Complex{TE}
  @time @testset "Matrix Multiply $T $(testset_name_suffix)" begin
    for n ∈ n_values
      for k ∈ k_values
        for m ∈ m_values
          A = rand(T, m, k)
          B = rand(T, k, n)
          b = rand(T, k)

          Are = real.(A)
          Bre = real.(B)
          bre = real.(b)

          A′ = permutedims(A)'
          B′ = permutedims(B)'
          AB = A * B
          A′B = A′ * B
          AB′ = A * B′
          A′B′ = A′ * B′
          Ab = A * b
          A′b = A′ * b

          AreB = Are * B
          ABre = A * Bre
          Areb = Are * b
          Abre = A * bre

          @test (Octavian.matmul(A, B)) ≈ AB
          @test (Octavian.matmul(A, Bre)) ≈ ABre
          @test (Octavian.matmul(Are, B)) ≈ AreB
          @test (Octavian.matmul(A′, B)) ≈ A′B
          @test (Octavian.matmul(A, B′)) ≈ AB′
          @test (Octavian.matmul(A′, B′)) ≈ A′B′

          @test (Octavian.matmul(A, b)) ≈ Ab
          @test transpose((Octavian.matmul(transpose(b), transpose(A)))) ≈ Ab
          @test (Octavian.matmul(A, bre)) ≈ Abre
          @test (Octavian.matmul(Are, b)) ≈ Areb
          @test (Octavian.matmul(A′, b)) ≈ A′b
          @test transpose((Octavian.matmul(transpose(b), transpose(A′)))) ≈ A′b

          @test (Octavian.matmul_serial(A, B)) ≈ AB
          @test (Octavian.matmul_serial(A, Bre)) ≈ ABre
          @test (Octavian.matmul_serial(Are, B)) ≈ AreB
          @test (Octavian.matmul_serial(A′, B)) ≈ A′B
          @test (Octavian.matmul_serial(A, B′)) ≈ AB′
          @test (Octavian.matmul_serial(A′, B′)) ≈ A′B′

          @test (Octavian.matmul_serial(A, b)) ≈ Ab
          @test transpose((Octavian.matmul_serial(
            transpose(b),
            transpose(A)
          ))) ≈ Ab
          @test (Octavian.matmul_serial(A, bre)) ≈ Abre
          @test (Octavian.matmul_serial(Are, b)) ≈ Areb
          @test (Octavian.matmul_serial(A′, b)) ≈ A′b
          @test transpose((Octavian.matmul_serial(
            transpose(b),
            transpose(A′)
          ))) ≈ A′b

          C = Matrix{T}(undef, n, m)'
          @test (Octavian.matmul!(C, A, B)) ≈ AB

          C1 = rand(T, m, n)
          C2 = copy(C1)
          α, β = T(1 - 2im), T(3 + 4im)
          @test (Octavian.matmul!(C1, A, B, α, β)) ≈
                Octavian.matmul!(C2, A, B, α, β)
        end
      end
    end
  end
end

function matmul_pack_ab!(C, A, B)
  M, N = size(C)
  K = size(B, 1)
  zc, za, zb = Octavian.zstridedpointer.((C, A, B))
  nspawn = min(Threads.nthreads(), Octavian.num_cores())
  GC.@preserve C A B begin
    if nspawn > 1 && sizeof(Int) >= 8
      threads, torelease = Octavian.PolyesterWeave.__request_threads(
        (nspawn - 1) % UInt32,
        Octavian.PolyesterWeave.worker_pointer(),
        nothing
      )
      @assert threads.i < Threads.nthreads()
      Octavian.matmul_pack_A_and_B!(
        zc,
        za,
        zb,
        Octavian.StaticInt{1}(),
        Octavian.StaticInt{0}(),
        M,
        K,
        N,
        threads,
        Octavian.W₁Default(),
        Octavian.W₂Default(),
        Octavian.R₁Default(),
        Octavian.R₂Default()
      )
      Octavian.PolyesterWeave.free_threads!(torelease)
    else
      Octavian.matmul_st_pack_A_and_B!(
        zc,
        za,
        zb,
        Octavian.StaticInt{1}(),
        Octavian.StaticInt{0}(),
        M,
        K,
        N,
        Octavian.W₁Default(),
        Octavian.W₂Default(),
        Octavian.R₁Default(),
        Octavian.R₂Default(),
        0
      )
    end
  end
  C
end

function test_real(
  ::Type{T},
  m_values,
  k_values,
  n_values,
  testset_name_suffix
) where {T}
  @time @testset "Matrix Multiply $T $(testset_name_suffix)" begin
    for n ∈ n_values
      for k ∈ k_values
        for m ∈ m_values
          A = rand(T, m, k)
          B = rand(T, k, n)
          b = rand(T, k)
          A′ = permutedims(A)'
          B′ = permutedims(B)'
          AB = A * B
          Ab = A * b
          @test (Octavian.matmul(A, B)) ≈ AB
          @test (Octavian.matmul(A′, B)) ≈ AB
          @test (Octavian.matmul(A, B′)) ≈ AB
          @test (Octavian.matmul(A′, B′)) ≈ AB
          @test (Octavian.matmul_serial(A, B)) ≈ AB
          @test (Octavian.matmul_serial(A′, B)) ≈ AB
          @test (Octavian.matmul_serial(A, B′)) ≈ AB
          @test (Octavian.matmul_serial(A′, B′)) ≈ AB
          @test (Octavian.matmul(A, b)) ≈ Ab
          @test (Octavian.matmul(A′, b)) ≈ Ab
          @test (Octavian.matmul(b', A'))' ≈ Ab
          @test (Octavian.matmul(b', A′'))' ≈ Ab
          @test (Octavian.matmul_serial(A, b)) ≈ Ab
          @test (Octavian.matmul_serial(A′, b)) ≈ Ab
          @test (Octavian.matmul_serial(b', A'))' ≈ Ab
          @test (Octavian.matmul_serial(b', A′'))' ≈ Ab
        end
      end
    end
    m = k = n = max(8Octavian.OCTAVIAN_NUM_TASKS[], 400)
    A = rand(T, m, k)
    B = rand(T, k, n)
    A′ = permutedims(A)'
    B′ = permutedims(B)'
    AB = A * B
    @test matmul_pack_ab!(similar(AB), A, B) ≈ AB
    @test matmul_pack_ab!(similar(AB), A, B′) ≈ AB
    @test matmul_pack_ab!(similar(AB), A′, B) ≈ AB
    @test matmul_pack_ab!(similar(AB), A′, B′) ≈ AB
  end
end

@time @testset "zero-sized-matrices" begin
  @test Octavian.matmul_serial(randn(0, 0), randn(0, 0)) == zeros(0, 0)
  @test Octavian.matmul_serial(randn(2, 3), randn(3, 0)) == zeros(2, 0)
  @test Octavian.matmul_serial(randn(2, 0), randn(0, 2)) == zeros(2, 2)
  @test Octavian.matmul_serial!(
    ones(2, 2),
    randn(2, 0),
    randn(0, 2),
    1.0,
    2.0
  ) == ones(2, 2) .* 2
  @test Octavian.matmul(randn(0, 0), randn(0, 0)) == zeros(0, 0)
  @test Octavian.matmul(randn(2, 3), randn(3, 0)) == zeros(2, 0)
  @test Octavian.matmul(randn(2, 0), randn(0, 2)) == zeros(2, 2)
  @test Octavian.matmul!(ones(2, 2), randn(2, 0), randn(0, 2), 1.0, 2.0) ==
        ones(2, 2) .* 2
end

@time @testset "zero-sized-matrix-vector" begin
  for T in (Float64, Float32, Int64, Int32)
    for (m, k) in ((0, 0), (0, 5), (5, 0), (0, 1), (1, 0), (3, 2))
      A = ones(T, m, k)
      x = ones(T, k)
      At = transpose(ones(T, k, m))
      Aa = adjoint(ones(T, k, m))
      expected = LinearAlgebra.mul!(zeros(T, m), A, x)

      for f in (Octavian.matmul_serial, Octavian.matmul)
        @test @inferred(f(A, x)) == expected
        @test @inferred(f(At, x)) == expected
        @test @inferred(f(Aa, x)) == expected
        @test @inferred(f(A, x, T(2))) == T(2) .* expected
        @test transpose(@inferred(f(transpose(x), transpose(A)))) == expected
      end

      for f! in (Octavian.matmul_serial!, Octavian.matmul!)
        # Guarded views: verify zero out-of-bounds writes and exact results
        room = fill(T(7), 128)
        y = view(room, 49:48+m)
        Av = view(ones(T, 64, 64), 17:16+m, 17:16+k)
        xv = view(ones(T, 128), 49:48+k)
        @test @inferred(f!(y, Av, xv)) === y
        @test count(!=(T(7)), view(room, 1:48)) == 0
        @test count(!=(T(7)), view(room, 49+m:128)) == 0
        @test collect(y) == expected

        # With α only (β defaults to Zero())
        fill!(room, T(7))
        @test @inferred(f!(y, Av, xv, T(2))) === y
        @test count(!=(T(7)), view(room, 1:48)) == 0
        @test count(!=(T(7)), view(room, 49+m:128)) == 0
        @test collect(y) == T(2) .* expected

        # With α and β (zero, one, bool, non-zero, StaticInt)
        for (α, β) in (
          (T(1), T(0)),
          (T(2), T(0)),
          (T(2), T(3)),
          (T(2), T(1)),
          (true, false),
          (true, true),
          (Octavian.StaticInt(2), Octavian.StaticInt(0)),
          (Octavian.StaticInt(2), Octavian.StaticInt(1))
        )
          init_vals = T.(1:m)
          y_oct = copy(init_vals)
          y_ref = copy(init_vals)
          @test @inferred(f!(y_oct, A, x, α, β)) === y_oct
          LinearAlgebra.mul!(y_ref, A, x, α, β)
          @test y_oct == y_ref

          # Transposed / adjoint matrices
          y_oct_t = copy(init_vals)
          @test @inferred(f!(y_oct_t, At, x, α, β)) === y_oct_t
          @test y_oct_t == y_ref

          # Guarded views with β
          fill!(room, T(7))
          copyto!(y, init_vals)
          @test @inferred(f!(y, Av, xv, α, β)) === y
          @test count(!=(T(7)), view(room, 1:48)) == 0
          @test count(!=(T(7)), view(room, 49+m:128)) == 0
          @test collect(y) == y_ref
        end

        # Floating-point NaN destination with β == 0 must overwrite with zeros,
        # and β == true / StaticInt(1) with K == 0 must preserve NaN.
        if T <: AbstractFloat
          for β0 in (T(0), -T(0), false, Octavian.StaticInt(0))
            y_nan = fill(T(NaN), m)
            @test @inferred(f!(y_nan, A, x, T(2), β0)) === y_nan
            @test y_nan == T(2) .* expected
            @test !any(isnan, y_nan)
          end
          y_nan3 = fill(T(NaN), m)
          @test @inferred(f!(y_nan3, A, x)) === y_nan3
          @test y_nan3 == expected
          @test !any(isnan, y_nan3)

          y_nan4 = fill(T(NaN), m)
          @test @inferred(f!(y_nan4, A, x, T(2))) === y_nan4
          @test y_nan4 == T(2) .* expected
          @test !any(isnan, y_nan4)

          if k == 0 && m > 0
            for β1 in (true, T(1), Octavian.StaticInt(1))
              y_nan1 = fill(T(NaN), m)
              @test @inferred(f!(y_nan1, A, x, T(2), β1)) === y_nan1
              @test all(isnan, y_nan1)
            end
          end
        end
      end
    end
  end

  # Sizes known to the compiler (StaticInt-indexed views, all-static and mixed)
  for (m_s, k_s) in (
    (Octavian.StaticInt(0), Octavian.StaticInt(0)),
    (Octavian.StaticInt(0), Octavian.StaticInt(5)),
    (Octavian.StaticInt(5), Octavian.StaticInt(0)),
    (Octavian.StaticInt(3), Octavian.StaticInt(2))
  )
    m = Int(m_s)
    k = Int(k_s)
    room = fill(7.0, 128)
    bufA = ones(64, 64)
    bufx = ones(128)

    y_s = view(room, Octavian.StaticInt(49):Octavian.StaticInt(48 + m))
    A_s = view(
      bufA,
      Octavian.StaticInt(17):Octavian.StaticInt(16 + m),
      Octavian.StaticInt(17):Octavian.StaticInt(16 + k)
    )
    x_s = view(bufx, Octavian.StaticInt(49):Octavian.StaticInt(48 + k))

    @test Octavian.static_size(y_s) === (m_s,)
    @test Octavian.static_size(A_s) === (m_s, k_s)
    @test Octavian.static_size(x_s) === (k_s,)

    y_d = view(room, 49:48+m)
    A_d = view(bufA, 17:16+m, 17:16+k)
    x_d = view(bufx, 49:48+k)

    expected = fill(Float64(k), m)

    for (y, A, x) in (
      (y_s, A_s, x_s),
      (y_d, A_s, x_d),
      (y_s, A_d, x_d),
      (y_d, A_d, x_s)
    )
      for f in (Octavian.matmul_serial, Octavian.matmul)
        @test @inferred(f(A, x)) == expected
        @test @inferred(f(A, x, 2.0)) == 2.0 .* expected
      end
      for f! in (Octavian.matmul_serial!, Octavian.matmul!)
        fill!(room, 7.0)
        fill!(y, NaN)
        @test @inferred(f!(y, A, x)) === y
        @test count(!=(7.0), view(room, 1:48)) == 0
        @test count(!=(7.0), view(room, 49+m:128)) == 0
        @test collect(y) == expected

        fill!(room, 7.0)
        fill!(y, NaN)
        @test @inferred(f!(y, A, x, 2.0, 0.0)) === y
        @test count(!=(7.0), view(room, 1:48)) == 0
        @test count(!=(7.0), view(room, 49+m:128)) == 0
        @test collect(y) == 2.0 .* expected

        fill!(room, 7.0)
        copyto!(y, Float64.(1:m))
        @test @inferred(f!(y, A, x, 2.0, 3.0)) === y
        @test count(!=(7.0), view(room, 1:48)) == 0
        @test count(!=(7.0), view(room, 49+m:128)) == 0
        @test collect(y) == 2.0 .* expected .+ 3.0 .* Float64.(1:m)
      end
    end
  end

  # Mismatched sizes involving empty arrays must still throw
  for f! in (Octavian.matmul_serial!, Octavian.matmul!)
    @test_throws AssertionError f!(zeros(0), zeros(0, 5), zeros(3))
    @test_throws AssertionError f!(zeros(5), zeros(5, 0), zeros(2))
    @test_throws AssertionError f!(zeros(2), zeros(0, 5), zeros(5))
  end
end
