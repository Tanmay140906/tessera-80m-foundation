import torch
"""
Possible errors due to bad Tokenisation:

LLM not being able to spell words
LLms not being able to reverse a string or simple computations
LLMs being worse at non english languages
LLM being bad at simple math
LLM is not end-to-end language modelling 

These are the most important errors faced by LLMs just due to bad tokenisation.
"""

#tokenisation is the most important but boring process in building an LLM.

#OUR GOAL:

# We want to take strings and feed them into language models 
#we need to tokenise strings into integers with fixed vocab
#use that and make a look up table of vectors
# feed those vectors into the transformer as input.

# we are trying to build only English-Based Tokeniser along with emojis.
#strings are made of unicode code points and UCPs are basically the unique number assigned to an abstract character in the Unicode Standard. You can use function ord() to get that. 

# print([ord(x) for x in "Hello World"])

# u can these array type methods to get UCP values for a string.

# we cannot use directly ord() right? as vocab would be very large. And Unicode is unstable.
# we use encodings  - UTF-8 , UTF-16, UTF-32 . Are the way in which we can take encode text and translate them into byte strings. So basically every ord() value is converted to a byte string of 1-4bytes in length.
#UTF-32 is fixed length. You can use .encode() for any strings to see the encodings.

# arr = list("Hello World".encode("utf-8")) #stick with utf-8 for our process.
#since this is byte length . 1 byte = 8bits. so only 256 possible length of tokens. So we cannot directly use utf-8 as a tokeniser. This is very very small vocab.

# So we will use Byte-Pair Encoding Algo which will allow us to compress these bytes to a variable amount. 

#aaaaababaa , len = 10 , vocab = 2
# byte pair converts the most occuring token into a single token to save space. Somethign like:
#ZZababZ (Z = aa) Our vocab now increased as we added a new token Z and we compressed the total no. of tokens
# we want to use minimum tokens with max vocab possible , so finding the sweet spot is the key task.
# then repeat this, like Y = ab
# ZZYYZ , len = 5, vocab = 4. 
# So we can repeat this process again and again in which we have initally 256 bytes and pair/combine most frequent bytes and replace it with another character to reduce token length(doing this recursively). This is called Byte Pair Encoding.

#RAW DATA: 

text = """In computing, byte-pair encoding (BPE),[1][2] or digram coding,[3] is an algorithm, first described in 1994 by Philip Gage, for encoding strings of text into smaller strings by creating and using a translation table.[4] A slightly modified version of the algorithm is used in large language model tokenizers.

The original version of the algorithm focused on compression. It replaces the highest-frequency pair of bytes with a new byte that was not contained in the initial dataset. A lookup table of the replacements is required to rebuild the initial dataset. The modified version builds "tokens" (units of recognition) that match varying amounts of source text, from single characters (including single digits or single punctuation marks) to whole words (even long compound words).[5][6][7]

Original algorithm
The original BPE algorithm operates by iteratively replacing the most common contiguous sequences of characters in a target text with unused 'placeholder' bytes. The iteration ends when no sequences can be found, leaving the target text effectively compressed. Decompression can be performed by reversing this process, querying known placeholder terms against their corresponding denoted sequence, using a lookup table. In the original paper, this lookup table is encoded and stored alongside the compressed text.

Example
Suppose the data to be encoded is:[8]

aaabdaaabac
The byte pair "aa" occurs most often, so it will be replaced by a byte that is not used in the data, such as "Z". Now there is the following data and replacement table:

ZabdZabac
Z=aa
Then the process is repeated with byte pair "ab", replacing it with "Y":

ZYdZYac
Y=ab
Z=aa
The only literal byte pair left occurs only once, and the encoding might stop here. Alternatively, the process could continue with recursive byte-pair encoding, replacing "ZY" with "X":

XdXac
X=ZY
Y=ab
Z=aa
This data cannot be compressed further by byte-pair encoding because there are no pairs of bytes that occur more than once.

To decompress the data, simply perform the replacements in the reverse order.

Modified algorithm
The original BPE algorithm is modified for use in language modeling, especially for large language models based on neural networks. Compared to the original BPE, the modified BPE does not aim to maximally compress text, but rather, to encode plaintext into "tokens", which are natural numbers.[9] All the unique tokens found in a corpus are listed in a token vocabulary. The token vocabulary can also include some other special tokens, relative to the use case. The size of the token vocabulary, in the case of GPT-3.5 and GPT-4, is 100258 (100000 from BPE algorithm and 258 included as special tokens).[10]

The modified tokenization algorithm initially treats the set of unique characters as 1-character-long n-grams (the initial tokens). Then, successively, the most frequent pair of adjacent tokens is merged into a new, longer n-gram and all instances of the pair are replaced by this new token. This is repeated until a vocabulary of prescribed size is obtained. Note that new words can always be constructed from final vocabulary tokens and initial-set characters.[11]

This modified BPE approach has been extended from spoken language to sign language in recent years.[12]

Example
Suppose we are encoding the previous example of "aaabdaaabac", with a specified vocabulary size of 6, then it would first be encoded as "0, 0, 0, 1, 2, 0, 0, 0, 1, 0, 3" with a vocabulary of "a=0, b=1, d=2, c=3". Then it would proceed as before, and obtain "4, 5, 2, 4, 5, 0, 3" with a vocabulary of "a=0, b=1, d=2, c=3, aa=4, ab=5".

So far this is essentially the same as before. However, if we only had specified a vocabulary size of 5, then the process would stop at vocabulary "a=0, b=1, d=2, c=3, aa=4", so that the example would be encoded as "4, 0, 1, 2, 4, 0, 1, 0, 3". Conversely, if we had specified a vocabulary size of 8, then it would be encoded as "7, 6, 0, 3", with a vocabulary of "a=0, b=1, d=2, c=3, aa=4, ab=5, aaab=6, aaabd=7". This is not maximally compressed, because modified BPE does not aim for maximum compression. Instead, it aims for an encoding that is efficient and practical for language model training.[13]

Byte-level BPE
In the above example, the output of the BPE is a vocabulary, which can be used to encode any text that is written with the letters "abcd". It will not be able to encode text containing other symbols, such as "no". Even giving each of the 26 letters an entry in the vocabulary, since there are many languages in the world using many different scripts, inevitably some symbols would be unencodable by such a vocabulary.

One solution is to replace any unencodable symbol with a special symbol named UNK ("unknown").

The byte-level BPE is another approach. It simply converts the text into UTF-8 first, and treat it as a stream of bytes. This guarantees that any text encoded in UTF-8 can be encoded by the BPE. This has been used in BERT-like models like RoBERTa, BART, and DeBERTa, and GPT-like models like GPT-2.[14][15][16]

See also
Re-Pair
Sequitur algorithm
References
 Gage, Philip (1994). "A New Algorithm for Data Compression". The C User Journal.
 "A New Algorithm for Data Compression". Dr. Dobb's Journal. 1 February 1994. Retrieved 10 August 2020.
 Witten, Ian H.; Moffat, Alistair; Bell, Timothy C. (1994). Managing Gigabytes. New York: Van Nostrand Reinhold. ISBN 978-0-442-01863-4.
 "Byte Pair Encoding". Archived from the original on 2016-03-26.
 Sennrich, Rico; Birch, Alexandra; Haddow, Barry (2015-08-31). "Neural Machine Translation of Rare Words with Subword Units". arXiv:1508.07909 [cs.CL].
 Brown, Tom B.; Mann, Benjamin; Ryde r, Nick; Subbiah, Melanie; Kaplan, Jared; Dhariwal, Prafulla; Neelakantan, Arvind; Shyam, Pranav; Sastry, Girish; Askell, Amanda; Agarwal, Sandhini (2020-06-04). "Language Models are Few-Shot Learners". arXiv:2005.14165 [cs.CL].
 "google/sentencepiece". Google. 2021-03-02. Retrieved 2021-03-02.
 Campesato, Oswald (2024-12-26). Large Language Models for Developers: A Prompt-based Exploration of LLMs. Walter de Gruyter GmbH. ISBN 978-1-5015-2095-2.
 Zhang, Xiang; Cao, Juntai; You, Chenyu (2024). "Counting Ability of Large Language Models and Impact of Tokenization". arXiv:2410.19730 [cs.CL].
 Raschka, Sebastian (2025-01-17). "Implementing A Byte Pair Encoding (BPE) Tokenizer From Scratch". Sebastian Raschka, PhD. Retrieved 2025-07-05.
 Paaß, Gerhard; Giesselbach, Sven (2022). "Introduction". Foundation Models for Natural Language Processing. Artificial Intelligence: Foundations, Theory, and Algorithms. pp. 1–17. doi:10.1007/978-3-031-23190-2_1. ISBN 9783031231902.
 Taro Miyazaki, Sihan Tan, Tsubasa Uchida, Hiroyuki Kaneko (May 25, 2024). "Sign Language Translation with Gloss Pair Encoding" (PDF). Proceedings of the 11th Workshop on the Representation and Processing of Sign Languages.
 Pai, Suhas (2025-03-06). Designing Large Language Model Applications: A Holistic Approach to LLMs. O'Reilly Media. ISBN 978-1-0981-5046-4.
 "Byte-Pair Encoding tokenization". Hugging Face NLP Course. Retrieved 2025-01-27.
 Yıldırım, Savaş; Chenaghlu, Meysam Asgari (2021-09-15). Mastering Transformers: Build state-of-the-art models from scratch with advanced natural language processing techniques. Packt Publishing Ltd. ISBN 978-1-80107-889-4.
 Wang, Changhan; Cho, Kyunghyun (2020-04-03). "Neural Machine Translation with Byte-Level Subwords". Proceedings of the AAAI Conference on Artificial Intelligence. 34 (5): 9154–9160. arXiv:1909.03341. doi:10.1609/aaai.v34i05.6451. ISSN 2374-3468.
vte
Data compression methods
Lossless
type	
Entropy	
Adaptive codingArithmeticAsymmetric numeral systemsGolombHuffman AdaptiveCanonicalModifiedRangeShannonShannon–FanoShannon–Fano–EliasTunstallUnaryUniversal Exp-GolombFibonacciGammaLevenshtein
Dictionary	
Byte-pair encodingLempel–Ziv 842LZ4LZJBLZOLZRWLZSSLZWLZWLSnappy
Other	
BWTCTWCMDelta IncrementalDMCDPCMGrammar Re-PairSequiturLDCTMTFPAQPPMRLE
Hybrid	
LZ77 + Huffman DeflateLZXLZSLZ77 + ANS LZFSELZ77 + Huffman + ANS ZstandardLZ77 + Huffman + context BrotliLZSS + Huffman LHA/LZHLZ77 + Range LZMARLE + BWT + MTF + Huffman bzip2
Lossy
type	
Transform	
Discrete cosine transform DCTMDCTDSTFFTWavelet DaubechiesDWTSPIHT
Predictive	
DPCM ADPCMLPC ACELPCELPLARLSPWLPCMotion CompensationEstimationVectorPsychoacoustic
Audio	
Concepts	
Bit rate ABRCBRVBRCompandingConvolutionDynamic rangeLatencyNyquist–Shannon theoremSamplingSilence compressionSound qualitySpeech codingSub-band coding
Codec
parts	
A-lawμ-lawDPCM ADPCMDMFT FFTLPC ACELPCELPLARLSPWLPCMDCTPsychoacoustic model
Image	
Concepts	
Chroma subsamplingCoding tree unitColor spaceCompression artifactImage resolutionMacroblockPixelPSNRQuantizationStandard test imageTexture compression
Methods	
Chain codeDCTDeflateFractalKLTLPRLEWavelet DaubechiesDWTEZWSPIHT
Video	
Concepts	
Bit rate ABRCBRVBRDisplay resolutionFrameFrame rateFrame typesInterlaceVideo characteristicsVideo quality
Codec
parts	
DCTDPCMDeblocking filterLapped transformMotion CompensationEstimationVectorWavelet DaubechiesDWT
Theory	
Compressed data structures Compressed suffix arrayFM-indexCompression ratioEntropyInformation theory TimelineKolmogorov complexityPrefix codeQuantizationRate–distortionRedundancySymmetrySmallest grammar problem
Community	
Hutter Prize
People	
Mark AdlerDavid A. HuffmanPhil Katz
Categories: Lossless compression algorithmsData compression"""
# So let us try to implement this basic idea:

class BytePairEncoding():
    def __init__(self, tokens,num_iters):

        self.tokens = tokens
        self.iterations = num_iters
        self.vocab_size = 256 + num_iters

    def get_pairwise_stats(self , tokens):
        
        counts = {}
        paired_list = list(zip(tokens, tokens[1:]))

        for item in paired_list:
            counts[item] = counts.get(item,0) + 1
        
        return max(counts , key=counts.get)

    def merge_pairs(self ,tokens , max_pair , new_id):
        new_tokens = []
        i = 0

        while i < len(tokens):
            if (i < len(tokens)-1 and tokens[i] == max_pair[0] and tokens[i+1] == max_pair[1]):
                new_tokens.append(new_id)
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1
        return new_tokens

    def forward(self):
        new_tokens = list(self.tokens)
        new_id = 256

        merges = {}
        # we are maintaing the merges we did so that at end we can decode again and get in the original utf-8 encoding

        for i in range(self.iterations):

            max_pair = self.get_pairwise_stats(new_tokens)
            print(f"Merging pair {max_pair[0] , max_pair[1]}, into a new index {new_id}")
            merges[max_pair] = new_id
            new_tokens = self.merge_pairs(tokens= new_tokens, max_pair= max_pair , new_id= new_id)
            new_id += 1
        return new_tokens,merges


tokens = list(text.encode("utf-8"))

bpe_iters = 50
print(f"Initial token length : {len(tokens)}")

print(f"Performing byte-pair encoding for {bpe_iters} iterations.")
bpe = BytePairEncoding(tokens=tokens ,num_iters= bpe_iters)
new_tokens , merges = bpe.forward()

print("\n \n \n")
print(f"Final token length : {len(new_tokens)}")
print(f"\n Merges performed: {bpe_iters}")
print(merges)

def merge_pairs(tokens , max_pair , new_id):
        new_tokens = []
        i = 0

        while i < len(tokens):
            if (i < len(tokens)-1 and tokens[i] == max_pair[0] and tokens[i+1] == max_pair[1]):
                new_tokens.append(new_id)
                i += 2
            else:
                new_tokens.append(tokens[i])
                i += 1
        return new_tokens


vocab = { idx : bytes([idx]) for idx in range(256)}
for (p0,p1), idx in merges.items():
    vocab[idx] = vocab[p0] + vocab[p1]

def decode(tokens):
    text_tokens = b"".join(vocab[idx] for idx in tokens)
    text = text_tokens.decode("utf-8" , errors = 'replace')

    return text
# print(decode([128]))

def encode(text, merges):
    tokens = list(text.encode("utf-8"))

    while len(tokens) > 1:
        pairs = [(tokens[i], tokens[i+1]) for i in range(len(tokens)-1)]

        pair = min(pairs, key=lambda p: merges.get(p, float('inf')))

        if pair not in merges:
            break

        idx = merges[pair]
        tokens = merge_pairs(tokens , pair, idx)
    return tokens
# print(encode("Hello world" , merges))

# when we encode decode together, it should return the same text right? That's when we take a validation set and run this tokenizer on unseen data.