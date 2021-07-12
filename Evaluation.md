The evaluation function of Koivisto makes use of a neural network. As of Koivisto 5.9, we use a neural network with 2 layers. The first layer has `12x64` inputs coresponding to a `piece,square` combination. The second layer consists of 512 neurons with ReLU activations. The outputs of those 512 neurons are summed up into the output neuron which does not apply any activation function.

# Input mapping
The inputs are mapped to the `12x64` using a relative, side-to-move approach. 
The function to compute the input index for a piece given its type [Pawn -> King], its color [White, Black], the square and which side has to move looks like this:

```
int  nn::Evaluator::index(bb::PieceType pieceType, bb::Color pieceColor, bb::Square square, bb::Color activePlayer) {
    
    constexpr int pieceTypeFactor  = 64;
    constexpr int pieceColorFactor = 64 * 6;

    const Square relativeSquare = activePlayer == WHITE ? square: mirrorSquare(square);
    
    return relativeSquare + pieceType * pieceTypeFactor + (pieceColor == activePlayer) * pieceColorFactor;
}
```

Incase of black having to move, it mirrors the square. Furthermore it ensure that the opponents pieces will always be stored inside the lower `6x64` inputs and the upper half contains the pieces of the side to move.

# Updating
Since the hidden activation depends on the side to move, we keep track of two accumulators at a time. With every move, we update both accumulators. Final evaluation only requires the computation of the last layer instead of all layers inside the network. For setting/unsetting a piece on the board, we use the following function:

```
template<bool value>
void nn::Evaluator::setPieceOnSquare(bb::PieceType pieceType, bb::Color pieceColor,
                                     bb::Square square) {
    int idxWhite = index(pieceType, pieceColor, square, WHITE);

    if (inputMap[idxWhite] == value)
        return;
    inputMap[idxWhite] = value;
    
    int idxBlack = index(pieceType, pieceColor, square, BLACK);
    int idx[N_COLORS]{idxWhite, idxBlack};
    
    for(Color c:{WHITE, BLACK}){
        auto wgt      = (__m256i*) (inputWeights[idx[c]]);
        auto sum      = (__m256i*) (summation[c]);
        
        
        if constexpr (value) {
            for (int i = 0; i < HIDDEN_SIZE / STRIDE_16_BIT; i++) {
                sum[i] = _mm256_add_epi16(sum[i], wgt[i]);
            }
        } else {
            for (int i = 0; i < HIDDEN_SIZE / STRIDE_16_BIT; i++) {
                sum[i] = _mm256_sub_epi16(sum[i], wgt[i]);
            }
        }
    }
}

```

To ensure that we do not set an input twice, we have an input map which prevents us from setting or unsetting an input twice.
When setting an input, we do add the weights connecting the specific input to the hidden layer to the accumulator `sum`. Since we use integers, this operation is exact and unsetting reverts the setting without a loss of accuracy.

# Discretization

Since the network training uses floating point operations, the weights need to be transformed in the first step.
For the input layer, we use 16-bit integer weights and a 16-bit integer bias. Updating the accumulator incrementally means that the accumulator also uses 16 bit. To prevent overflow, the last layer uses 16-bit weights but uses a fused add-multiply into a 32-bit value. The output-bias is also 32 bit. In order to convert the floating values to integer, we convert them when loading the network at the start of the program.

We make use of two different multiplier for the weights/bias of the first layer and the weights/bias of the second layer.

```
#define INPUT_WEIGHT_MULTIPLIER  (256)
#define HIDDEN_WEIGHT_MULTIPLIER (256)

// read weights
    for (int i = 0; i < INPUT_SIZE; i++) {
        for (int o = 0; o < HIDDEN_SIZE; o++) {
            float value = data[memoryIndex++];
            UCI_ASSERT(std::abs(value) < ((1ull << 15) / INPUT_WEIGHT_MULTIPLIER));
            inputWeights[i][o] = round(value * INPUT_WEIGHT_MULTIPLIER);
        }
    }
    
    // read bias
    for (int o = 0; o < HIDDEN_SIZE; o++) {
        float value = data[memoryIndex++];
        UCI_ASSERT(std::abs(value) < ((1ull << 15) / INPUT_WEIGHT_MULTIPLIER));
        inputBias[o] = round(value * INPUT_WEIGHT_MULTIPLIER);
    }

    // read weights
    for (int o = 0; o < OUTPUT_SIZE; o++) {
        for (int i = 0; i < HIDDEN_SIZE; i++) {
            float value = data[memoryIndex++];
            UCI_ASSERT(std::abs(value) < ((1ull << 15) / HIDDEN_WEIGHT_MULTIPLIER));
            hiddenWeights[o][i] = round(value * HIDDEN_WEIGHT_MULTIPLIER);
        }
    }
    
    // read bias
    for (int o = 0; o < OUTPUT_SIZE; o++) {
        float value = data[memoryIndex++];
        UCI_ASSERT(std::abs(value) < ((1ull << 31) / HIDDEN_WEIGHT_MULTIPLIER / INPUT_WEIGHT_MULTIPLIER));
        hiddenBias[o] = round(value
                              * HIDDEN_WEIGHT_MULTIPLIER
                              * INPUT_WEIGHT_MULTIPLIER);
```
