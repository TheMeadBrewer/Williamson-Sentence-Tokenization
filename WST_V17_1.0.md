# Williamson Sentence Tokenization

Lossless framing of prose and source code with a Rust implementation

**Version 1.0**

Matthew Williamson / Independent researcher / December 2026

## Abstract

Language is shaped by the physical and cognitive constraints of the beings who create it. Across generations, humanity has developed structures through which thought is formed, organized and transmitted. These structures constitute an inheritance of accumulated human experience. We propose the sentence as an atom of linguistic thought. We hypothesize that the coherence of a sentence arises in part from the relationships among its constituents, including their order, punctuation, spacing and arrangement. Williamson Sentence Tokenization (WST) seeks to preserve this inheritance in a form accessible to a learning system. The sentence serves as the atomic unit of presentation, retaining its complete internal structure for examination by the learning system.

Its Rust implementation, Delta V17, segments prose at inferred sentence and layout boundaries, distinguishing lines likely ended by the margin from those likely ended by the writer. It frames code by physical line and provides a bounded row mode for other inputs. The Delta Encoding (DENC) binary format stores variable-length byte spans together with their structural relations. It requires no trained vocabulary.

Across all 14 validation runs, Delta V17 reconstructed the target bytes exactly and passed the DENC format checks. On one workstation, V17 encoded 143.72 GB of Cosmopedia in 80.363 seconds (1.79 GB/s). This rate measures file-to-file framing throughput only. Whether presenting sentences whole helps a model learn from fewer examples remains an open question. We invite researchers to reproduce the measurements on larger systems and share their findings. Our own forthcoming work will investigate WST in small language models.

## 1 The breath of a line

Watching the movement of tokens and lines in an early implementation brought back the rhythm of a mechanical typewriter.

> "Something clicked inside, more in the word based version than the sentence based. Advance one *click*. Advance one *click*. Period *click*. End of sentence, hit carriage return, *ding*. I worked a mechanical typewriter, well because I am that old. So the movement made sense. In my head, from experience."

A typewriter is a two-dimensional grid by construction. The carriage steps across; the platen turns down. Every movement is an advance or a return. Near the margin a bell warns the typist. A return before the bell is the writer's choice. A return at the bell belongs to the machine. The carriage has disappeared from modern text. Its right margin is still there.

Speech came first. A speaker may pause, draw breath, finish a thought or hold the floor in silence. A writer can suggest some of that timing with a full stop, a blank line or the placement of a phrase on a line of its own. Writing also gives us freedoms that speech does not. A sentence can run far beyond a single breath.

We use *breath* to name the pacing a reader can hear in the arrangement of words. A line may end because a poet chose to leave a word hanging. It may end because the carriage ran out of room. In a plain text file, the same byte can mark either event.

Bhyravajjula et al. [1] examined whitespace in 19,000 published English-language poems. Their study documents how poets use space on the page and how text processing can alter that spacing. An encoder can preserve only the arrangement that reaches it.

The engineering question follows from that ambiguity. Can an encoder preserve exactly where the text breaks, offer an explicit judgment about the role of the break, and leave a reader free to disagree with that judgment?

> **Design premise.** Whitespace can carry meaning. The record should preserve the evidence for a break even when the encoder's interpretation of it is wrong.

### 1.1 What should count as a unit?

Consider these two settings of a short passage. Read them aloud. The words and punctuation are the same. The second setting gives the last word a line to itself.

```text
The boat came back empty.

The boat came back
empty.
```

In a poem the pause before *empty* might be the point. In a narrow newspaper column, the typesetter may have had no choice. No examination of those two lines alone can settle the author's intention. Surrounding lines supply evidence. Repeated breaks near a common margin followed by lowercase continuations suggest a width constraint. An isolated short line amid verse suggests another reading.

Code poses a related question. The fixed columns of a punched card illustrate how a writing medium can constrain placement. A modern program may use indentation to express scope, align related expressions or simply satisfy a formatter. For code, WST chooses a directly observable unit, the physical line. It preserves indentation without claiming to identify a complete statement.

### 1.2 Three answers in prior work

Every language model answers one question before training begins: at what level of organization is language presented to it?

Subword BPE answers with pieces. Frequent pieces can be reused to represent rare or previously unseen words [2]. SentencePiece makes it practical to learn those pieces directly from raw sentences [3]. A reversible byte-level BPE implementation can preserve every space and newline [4]. A sequence of piece IDs alone supplies no designated field for the judgment that a particular newline continues a sentence across a margin.

Hwang, Wang and Gu ask whether a language model can learn where to group its own input. H-Net starts from bytes and learns content-dependent boundaries during training. Successive levels can group smaller chunks into larger ones [5]. Meta's Large Concept Models make a different choice. They use a sentence embedding as the unit of prediction and motivate it through reasoning at several levels of abstraction [6].

WST answers with the sentence, and keeps the structure around it. This paper builds that answer and measures it; whether it is the better answer is a question for training.

### 1.3 WST's choice

WST assigns an inspectable relation before training. A reader can examine a particular break, reconstruct the text, and test a different interpretation against the same bytes. This separates two empirical questions. Did we preserve the passage? Did we divide it in a way that helps a reader or model? The relation field descends from an earlier decision in this project: whitespace is recorded as position and structure, not compressed as content.

> **Terminology.** A unit is a span selected by the rules. A record stores a unit or part of one. Counts in this paper measure physical records. They do not count human judgments about sentences or neural operations.

### 1.4 Why the sentence

WST begins with the premise that a sentence can hold a thought. A heading, a line of verse or a single word set apart on a page can do so too. Writers use punctuation, spacing and line breaks to guide the reader. WST records its interpretation of those cues alongside the original text.

The sentence is the default unit of presentation in prose. Its words, punctuation and spaces remain available together, in order, even when storage limits divide a unit across records. A learner can examine the parts and the whole without assigning each sentence a vocabulary ID or reducing it to a single vector.

Liu, Li and Xu [7] tested whether it matters where a model encounters a break. They inserted the same number of delimiters at sentence boundaries or at random positions. In their experiments, the models performed better when the delimiters fell at sentence boundaries. Their work used prompting and fine-tuning. We ask whether presenting that structure from the beginning of training changes how much experience a learner needs.

The proposed spatial representation (GDENC) and its implications for memory will be addressed separately.

> **Chosen for meaning.** The choice of unit preceded the speed measurements. Section 5 asks whether that choice helps a model learn.

## 2 The same passage, two ways

The examples below are verbatim tool output. Each passage was encoded by the V17 release binary with `--mode prose --no-srp` and by tiktoken 0.12.0 (`o200k_base`, `encode_ordinary`). Both reconstructed their input byte for byte. In the WST tables, ↵ marks a line break as stored (LF in Figure 1, CRLF in Figure 2) and ␣ marks a leading or trailing space stored in the record.

### 2.1 The boat, on its own

**Figure 1.** The §1.1 passage as a standalone 52-byte file.

| Record | delta | C | Bytes | Payload |
| ---: | ---: | ---: | ---: | --- |
| 0 | 0 | 0 | 27 | `The boat came back empty.↵↵` |
| 1 | 2 | 0 | 19 | `The boat came back↵` |
| 2 | 2 | 0 | 6 | `empty.` |

```text
o200k_base, 13 tokens:
The| boat| came| back| empty|.\n\n|The| boat| came| back|\n|empty|.
```

The break before *empty* meets all three local tests for a possible margin wrap (Appendix C.1). The sample has only three nonempty lines, below the minimum of eight needed for a hard-wrap estimate. V17 therefore applies the soft-wrap rule and marks the break before *empty* as structural (delta 2).

tiktoken preserves the same bytes, but the symbols change. In the first setting, *empty* follows a space and is token 8213. In the second it follows the line break and is token 6857. The word is the same; the symbol a model receives is not.

### 2.2 Prose, a margin and verse

**Figure 2.** Lewis Carroll, *Through the Looking-Glass* (1871), Project Gutenberg #12, lines 437–448: 12 lines, 403 bytes, CRLF line endings, wrapped near 70 columns.

| Record | delta | C | Bytes | Payload |
| ---: | ---: | ---: | ---: | --- |
| 0 | 0 | 0 | 79 | `She puzzled over this for some time, but at last a bright thought↵struck her.␣` |
| 1 | 1 | 0 | 48 | `“Why, it’s a Looking-glass book, of course!␣` |
| 2 | 1 | 0 | 82 | `And if I hold↵it up to a glass, the words will all go the right way again.”↵↵` |
| 3 | 2 | 0 | 38 | `This was the poem that Alice read.↵↵` |
| 4 | 2 | 0 | 16 | `JABBERWOCKY.↵↵` |
| 5 | 2 | 0 | 39 | `’Twas brillig, and the slithy toves↵` |
| 6 | 2 | 0 | 38 | `␣␣␣␣Did gyre and gimble in the wabe;↵` |
| 7 | 2 | 0 | 31 | `All mimsy were the borogoves,↵` |
| 8 | 2 | 0 | 32 | `␣␣␣␣And the mome raths outgrabe.` |

The token listing below starts a new display line after each printed `\r\n`. Only the vertical bars mark token boundaries. A token can contain more than one line ending.

```text
o200k_base, 115 tokens:
She| puzzled| over| this| for| some| time|,| but| at| last| a| bright| thought|\r\n
|str|uck| her|.| “|Why|,| it|’s| a| Looking|-gl|ass| book|,| of| course|!| And| if| I| hold|\r\n
|it| up| to| a| glass|,| the| words| will| all| go| the| right| way| again|.”|\r\n
\r\n
|This| was| the| poem| that| Alice| read|.\r\n
\r\n
|J|AB|BER|WO|CK|Y|.\r\n
\r\n
|’T|was| brill|ig|,| and| the| sl|ith|y| to|ves|\r\n
|   | Did| gy|re| and| gim|ble| in| the| w|abe|;\r\n
|All| mim|sy| were| the| bor|og|oves|,\r\n
|   | And| the| m|ome| r|aths| out|gr|abe|.
```

The excerpt has nine nonempty lines, two of them lowercase continuations at the margin, enough for V17 to classify it as hard-wrapped. Records 0 and 2 each hold a sentence across a margin wrap. Records 1 and 2 are ordinary sentence steps (delta 1). The sentence before the poem, the title and each line of verse stand as separate structural units (delta 2). Nine records describe the passage, with no vocabulary.

tiktoken describes the same bytes in 115 pieces. The coined words fragment (`brill|ig`, `sl|ith|y`, `bor|og|oves`, `out|gr|abe`). *struck*, which begins a line after the first margin wrap, is split into `str|uck`.

Carroll invented many of the words in this stanza. WST needs no knowledge of what *brillig*, *slithy*, *toves* or *borogoves* mean to keep the poem's organization: the title, the four lines and the break before the verse come from punctuation, line breaks and layout alone, and an invented word is framed the same way as a familiar one. BPE's pieces, by contrast, depend on what its vocabulary has seen and on where a word falls: the invented words fracture, and so does the familiar *struck* at the start of a line. A reader can recognize the shape of a poem without understanding every word in it. WST offers a computational analogue of that distinction.

**Reconstruction.** The nine records contain all 403 bytes of the excerpt. Encoding it with one worker and with eight produced identical DENC files. The verifier confirmed the byte sequence and record format.

**Where the indentation goes.** In Figure 2, records 6 and 8 begin with the four spaces that indent their lines. At these boundaries the prose scanner leaves the line ending with the preceding record and gives the incoming line its indentation (Appendix B.2, rule 4). A reader can recover each verse line’s indentation from that record alone.

## 3 How WST works

WST reads a byte string *T* and emits a sequence of records. Each record holds verbatim bytes and a one-byte tag. Decoding appends each payload, followed by any newline its tag indicates, and must reproduce *T* exactly: **D(E(T)) = T**. That identity covers byte values, multiplicity and order. WST performs no whitespace normalization, case folding or Unicode normalization.

One of three modes governs a file. **Prose** ends units at accepted sentence punctuation or at a structural line break, and decides from local evidence whether a line break is a margin wrap or a writer's break. **Code** frames each physical line, indentation included. **Entropic** frames mechanical rows for other inputs. The user can select a mode explicitly or leave the choice to the detector (Appendix A).

WST's prose rules are built for text that carries the writer's structure. Where that structure is absent, WST can fall back to Entropic mode. It preserves every byte and makes no claim about where a thought begins or ends.

Two fields in each tag carry structure. **delta** looks backward: 0 marks the origin or the continuation of a split unit, 1 an ordinary sequential step, 2 a structural break such as a paragraph, heading or verse line. **C** looks forward: 1 means the unit continues in the next record. The segmentation budget is 2,048 bytes. At a natural prose ending, up to 32 bytes of closing delimiters and 512 bytes of whitespace can extend the payload to 2,592 bytes (Appendix C.3). The full rules and the binary grammar are given in Appendices B–D.

### 3.1 Establish the reference before encoding

| Input path | Reference T for byte comparison |
| --- | --- |
| Raw, `--no-srp` | Exactly S, the source file. Use for a direct claim about the original file. |
| Restoration off or bypassed | Exactly S. Recognized code extensions bypass automatic restoration. |
| SRP-lite | Bytes after global escape substitution. Outer wrappers can remain. Valid JSON is not guaranteed. |
| SRP-text | Extracted text fields from JSON Lines. The source wrappers are outside the reconstruction claim. |

The optional Semantic Restoration Protocol (SRP) precedes segmentation. Retain the transformed reference with `--keep-srp` when comparing restored data. A successful comparison against that file cannot establish reversibility of the upstream transformation.

### 3.2 Two verdicts for each encoded file

| Check | What a pass establishes for that run |
| --- | --- |
| Bytes | The reconstructed stream matches the selected reference in order and extent. The end sentinel was confirmed. |
| Format | Records satisfy the verifier's type, transition, newline, continuation and payload-length checks. |
| Boundary quality | Requires a separate reference judgment. Both checks above can pass even when a sentence boundary is misplaced. |

## 4 Workstation results

The release matrix contains 14 runs on 13 corpora. Every entry passed byte and format verification. The two crawl rows are alternative targets derived from the same 2,901,049,464-byte file. Counting that file once (Crawl · lite), the distinct corpora total 208.67 GB in 2,195,508,913 records; Table 1's sum, 211.40 GB in 2,218,348,548 records, includes both crawl targets and so measures verification work.

| Corpus | Mode | GB | Records | B/rec | Encode | Verify |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FLORES-200 | P | 0.080 | 446,105 | 178.2 | 0.83 | 1.57 |
| enwik8 | E | 0.100 | 1,128,266 | 88.6 | 1.22 | 1.15 |
| Rust | C | 0.258 | 7,267,618 | 35.5 | 1.64 | 0.65 |
| WikiText-103 | P | 0.544 | 4,020,653 | 135.3 | 2.13 | 1.54 |
| enwik9 | E | 1.000 | 13,148,859 | 76.1 | 2.03 | 1.18 |
| Pile sample | E | 1.074 | 12,385,743 | 86.7 | 2.15 | 1.28 |
| Linux | C | 1.385 | 36,568,143 | 37.9 | 2.26 | 0.70 |
| Crawl · lite | P | 2.887 | 22,845,075 | 126.4 | 3.26 | 1.43 |
| Crawl · text | P | 2.734 | 22,839,635 | 119.7 | 2.72 | 1.38 |
| CodeParrot | C | 5.325 | 139,108,050 | 38.3 | 2.31 | 0.66 |
| FineWeb-Edu | P | 10.737 | 102,565,322 | 104.7 | 2.41 | 1.34 |
| PG-19 | P | 11.509 | 110,323,554 | 104.3 | 2.15 | 1.33 |
| Gutenberg | P | 30.044 | 285,534,756 | 105.2 | 2.38 | 1.47 |
| Cosmopedia | P | 143.724 | 1,460,166,769 | 98.4 | 1.79 | 1.45 |

Table 1. P = Prose, C = Code, E = Entropic. GB denotes 10⁹ target bytes. B/rec is target bytes divided by physical records. Both rates are decimal GB/s. Encode timing starts after SRP. Verify includes decoding and comparison. For unrounded byte and record counts, see [V17_RESULTS_SUMMARY.md](V17_RESULTS_SUMMARY.md).

### 4.1 Conditions and observations

Windows, AMD Ryzen 9 9950X3D (16 cores, 32 threads, 128 MB L3), 64 GB RAM, native CPU release build, thin LTO. Input came from a Corsair MP700 ELITE and output went to a separate MP600 CORE XT. These are file-output timings with no controlled cache-state comparison or repeated-run confidence intervals. On the Gigabyte X870E AORUS ELITE WIFI7 motherboard, X3D Turbo Mode was disabled before the release suite. The December 14 tiktoken run also recorded 16 cores and 32 logical processors.

Cosmopedia produced 147,093,268,414 output bytes from 143,724,215,785 input bytes, a 2.34% increase. DENC output-to-input byte ratios across the matrix range from 1.0001 to 1.0281. The highest observed prose payload was 2,064 bytes on Gutenberg. FLORES-200 required the fallback path for 18 of 38 chunks and recorded zero forced splits.

On December 16, 2026, a single suite run encoded and verified all 14 entries in Table 1, including Cosmopedia and both Crawl restorations, in 285.3 seconds overall. Individual encoding times exclude restoration. A separate earlier run verified the raw Crawl input in Entropic mode. Appendix E.5 gives reproduction instructions and checksums for three public inputs.

### 4.2 File-to-file encoding with V17 and tiktoken

Table 2 pairs the December 16 V17 results with the December 14 tiktoken measurements on the same target bytes. V17 writes verbatim spans with structural tags and lengths in native Rust. The stock tiktoken Python batch API produces subword vocabulary IDs (`o200k_base`). The timings cover reading, encoding and writing. They exclude neural processing and cannot establish whether either representation improves learning (§5.7).

Both encoders used eight worker threads. Both timers run file to file, from opening the input on one drive to the flushed output on the second drive. Vocabulary loading and warm-up are excluded. SRP preparation is excluded from both sides. tiktoken's timer also includes an `fsync` at end of file, which V17's does not. On multi-gigabyte runs this accounts for under 1% of tiktoken's time. The tiktoken harness reads, decodes, encodes and writes in turn, without overlap.

| Corpus | Mode | GB | V17 records | V17 B/rec | V17 GB/s | o200k tokens | o200k B/tok | o200k GB/s | o200k tokens per record | Round-trip |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| FLORES-200 | P | 0.080 | 446,105 | 178.2 | 0.83 | 22,649,940 | 3.51 | 0.053 | 50.77 | PASS / PASS |
| enwik8 | E | 0.100 | 1,128,266 | 88.6 | 1.22 | 25,426,300 | 3.93 | 0.054 | 22.54 | PASS / PASS |
| Rust | C | 0.258 | 7,267,618 | 35.5 | 1.64 | 65,114,113 | 3.96 | 0.0011 | 8.96 | PASS / PASS |
| WikiText-103 | P | 0.544 | 4,020,653 | 135.3 | 2.13 | 119,732,325 | 4.54 | 0.036 | 29.78 | PASS / PASS |
| enwik9 | E | 1.000 | 13,148,859 | 76.1 | 2.03 | 270,616,861 | 3.70 | 0.031 | 20.58 | PASS / PASS |
| Pile sample | E | 1.074 | 12,385,743 | 86.7 | 2.15 | 261,217,065 | 4.11 | 0.033 | 21.09 | PASS / PASS |
| Linux | C | 1.385 | 36,568,143 | 37.9 | 2.26 | 423,395,208 | 3.27 | 0.026 | 11.58 | PASS / PASS |
| Crawl · lite | P | 2.887 | 22,845,075 | 126.4 | 3.26 | 625,657,307 | 4.61 | 0.037 | 27.39 | PASS / PASS |
| Crawl · text | P | 2.734 | 22,839,635 | 119.7 | 2.72 | 572,052,436 | 4.78 | 0.037 | 25.05 | PASS / PASS |
| CodeParrot | C | 5.325 | 139,108,050 | 38.3 | 2.31 | 1,251,471,321 | 4.25 | 0.032 | 9.00 | PASS / PASS |
| FineWeb-Edu | P | 10.737 | 102,565,322 | 104.7 | 2.41 | 2,233,569,674 | 4.81 | 0.035 | 21.78 | PASS / PASS |
| PG-19 | P | 11.509 | 110,323,554 | 104.3 | 2.15 | 2,807,098,453 | 4.10 | 0.029 | 25.44 | PASS / PASS |
| Gutenberg | P | 30.044 | 285,534,756 | 105.2 | 2.38 | 7,390,297,747 | 4.07 | 0.034 | 25.88 | PASS / PASS |
| Cosmopedia | P | 143.724 | 1,460,166,769 | 98.4 | 1.79 | 26,234,563,640 | 5.48 | 0.040 | 17.97 | PASS / PASS |

Table 2. Encode rates in decimal GB/s, file to file. Round-trip gives V17 / tiktoken byte-exact reconstruction against T. "o200k tokens per record" is the average number of subword IDs that span one WST record on that corpus.

The eight prose runs cover seven corpora, including two restorations of the same crawl source. From 202.26 GB of input across those runs, WST produced 2.01 billion records averaging 100.69 source bytes each and tiktoken produced 40.01 billion tokens averaging 5.06 source bytes each. The tokens-per-record column compares the number of units each encoder produces from the same text. How many positions a model processes and at what computational cost depend on its architecture. The figure varies with genre. It is highest on FLORES-200, whose long sentences are often multi-byte UTF-8, and lowest on code, where a record is one physical line.

V17 frames text into lossless units at 1.79–3.26 GB/s on inputs of at least 1 GB. The median throughput of the stock tiktoken pipeline on prose was 0.036 GB/s. We did not time sentence segmenters such as Punkt [8]. A comparison with those systems would address prose segmentation throughput more directly.

For each prose run we divided V17 throughput by tiktoken throughput. The median of those eight ratios was 69.4× (range 15.7×–88.9×, Cosmopedia 44.7×). The ratios reflect differences in the work performed, the implementations and the I/O pipelines. These measurements cannot isolate the contribution of sentence framing. FLORES-200 was the smallest prose input. On that file V17 recorded its lowest prose throughput and tiktoken its highest. We did not isolate the cause.

**Rust outlier.** Both pipelines processed the same 257,937,571-byte file. After a three-byte UTF-8 byte order mark, the file contains two identical copies of a 65,449,121-byte block followed by two identical copies of a 63,519,663-byte block. Two distinct compiler regression test lines (rust-lang/rust #16624) therefore occur twice each. Each contains 400,000 consecutive `x` bytes. These four occurrences account for most of the tiktoken runtime on this file (227.49 s overall, compared with 0.157 s for V17). `o200k_base` matches each run as a single pre-tokenization piece and took about 100 seconds of CPU time per line in isolation. The probe did not establish a scaling law across input lengths. V17 splits overlong code lines linearly at its 2,048-byte record limit. The remaining 256 MB of that file encoded with tiktoken at about 0.032 GB/s, in line with the other code corpora. The Rust row is outside the prose comparison. Its timing describes this duplicated input and should not be generalized to typical Rust source.

**Sensitivity to the crawl runs.** Counting either restoration once and omitting the other gives a median throughput ratio of 68.29× across seven prose corpora in both cases. The input totals are 199.52 GB with SRP-lite and 199.37 GB with SRP-text.

## 5 What might a model gain?

**At what level of organization should a learning machine encounter human language?**

When a parent reads a story aloud, a child hears where the reader pauses, which word carries the emphasis and when a thought comes to a close. A teacher can read the same words twice and change the sense by moving a pause. Written language gives the reader clues to that performance through punctuation, spacing and arrangement.

### 5.1 Structural inheritance

We call these conventions an inheritance because each generation learns to use distinctions that earlier speakers and writers developed. Our hypothesis is that a model given explicit guidance about which words belong together can learn some of their relationships from fewer examples. The question is whether that guidance helps on passages the model has never seen.

### 5.2 Receiving the sentence whole

Kaplan et al. [9] found that, after several layers of processing, they could often recover a whole word from the internal state associated with its final subword. Busigin and Pinter [10] traced how information from earlier fragments reaches that final position and combines with the fragment already there. Neither study measured how much computation a different presentation could save.

What might a learner discover if it could examine a whole sentence and its parts together from the outset? Consider the word *followed*. Knowing where the word begins and ends still leaves a question. Who followed whom?

WST supplies a proposed sentence boundary and preserves the evidence inside it. The learner still has to discover words, identify their roles and relate them to one another. We propose giving it simultaneous access to the ordered bytes and the structural information that accompanies them. The following examples separate two kinds of relationship a learner would need to discover.

### 5.3 Relationships within the sentence

> The sky is purple.  
> Purple sky the is.

A purple sky is perfectly possible. What strikes an English reader as unusual in the second line is the arrangement of the words. A learner might distinguish these lines simply by recognizing familiar word sequences. A harder test keeps both sentences grammatical.

> The dog followed the boy.  
> The boy followed the dog.

Ask who followed whom. Reverse the order of the participants and check whether the answer changes correctly for both sentences. Reserve unfamiliar combinations of nouns and verbs for evaluation. Both a lossless BPE sequence and WST preserve word order. The experiment asks what the learner gains when the boundaries of the whole are also explicit.

### 5.4 Relationships between sentences

> The dog followed the boy. A moment later, the boy stopped. So did the dog.

The final sentence leaves the action unstated. A reader supplies it from the preceding sentence. Replace “stopped” with “turned” and the same four words describe a different event. Test whether the model updates its answer to “What did the dog do?” across unseen passages. A useful sentence boundary should allow the learner to carry meaning across it.

### 5.5 Continuity, cadence and layout

A novel printed at two widths invites the same reading across different margin breaks. Moving a deliberate pause in a poem can change the reading. Test both effects on unseen works. Measure how often answers to the same questions change under reflow, then ask the model to distinguish original verse from reflowed versions. Have independent readers mark intentional breaks and report their disagreements. Greater stability across margins at the expense of sensitivity to verse would weaken the joint hypothesis.

### 5.6 The cost of an explicit judgment

WST can misread a boundary. The original bytes let a reviewer inspect the error, but a model may still learn from the mistaken label. Compare performance on passages where readers agree with WST and those where they disagree. A method that learns its own boundaries, such as H-Net [5], raises a further question. When does a learner benefit from discovering the grouping itself?

A model can learn where to put a period without learning who did what. Zhou et al. [11] trained models with fewer than one billion parameters to restore punctuation alongside their usual prediction task. Better boundary prediction did not reliably improve performance on tasks requiring structural understanding. That distinction guides our choice of tests.

### 5.7 Experimental validation

Train matched small models on the same source bytes in the same order. Compare WST framing with and without structural labels, keeping the boundaries fixed. Then compare the unlabeled units with spans of matched lengths whose boundaries have been shifted independently of sentence structure. Preserve every byte and its position in the source sequence. These comparisons separate the contribution of the labels from that of the grouping.

Include a baseline that receives the same bytes without grouping. If sentence boundaries outperform shifted boundaries but both trail the ungrouped baseline, the result would show that misplaced breaks hurt, while leaving the benefit of adding breaks unproven.

Compare WST separately with BPE and learned chunking [5]. Keep the source passages and parameter budgets comparable. Report results by architecture family. Where models assign probabilities to the same source text, report loss in bits per source byte.

Measure accuracy on held-out tasks at equal amounts of training data and, separately, at equal training compute. Include the cost of processing the contents of each unit. Repeat across training seeds and report variation. The hypothesis in §5.1 gains support if the guided model consistently reaches a specified accuracy with fewer examples. Faster file encoding alone cannot establish that result.

## 6 Limits and independent review

WST assigns no integer identity to a sentence. Two identical sentences each carry their own bytes. A previously unseen span takes the same path as a familiar one, so an encoder vocabulary growth curve and an unknown-token rate are undefined here. The format stores repeated payloads and allows variable record lengths. How a model consumes these records remains an open design question.

Sentence boundary detection [8], reversible text segmentation [12] and line-aware code modeling [13] each have precedents. WST combines explicit incoming relations, forward continuation flags and verbatim spans in one binary grammar. We make no priority claim.

The rules can merge a lowercase sentence start with preceding prose. A capital after an abbreviation can be ambiguous. Scripts without case or ASCII punctuation offer fewer cues. Physical lines may span portions of a single code statement.

During calibration, the wrap classifier identified 14,184 of 14,326 windows in the hard-wrapped Gutenberg corpus as hard-wrapped, compared with none of 260 WikiText-103 windows. These observations demonstrate sensitivity to contrasting formatting conventions. We have not yet measured agreement with independent human judgments at individual sentence or line boundaries. The reported lossless reconstruction and format verification results establish fidelity to the input and encoding grammar. Boundary accuracy remains a separate empirical question.

On Gutenberg, revising prose chunk selection changed the record count from 285,541,228 to 285,534,757. Assigning indentation to the incoming line then reduced the count by one, to 285,534,756. Record counts can change across revisions even when both reproduce the same bytes. Appendix E.1 describes the separate check for worker determinism within a revision.

Independent reviewers can test larger systems by varying worker count, available memory and storage bandwidth separately. We invite reports of repeated file-output timings, both verifier verdicts and specific passages where the rules misread an author's break. §4.2 compares framing throughput with stock tiktoken; it does not compare the cost of producing model input.

The [Rust reference implementation](https://github.com/TheMeadBrewer/Williamson-Sentence-Tokenization) is available under the [MIT License](LICENSE). The source, tests and supporting files for this paper are pinned at [commit e4e8adaf9f56ea714d29bb8cc900f13f6c40453c](https://github.com/TheMeadBrewer/Williamson-Sentence-Tokenization/tree/e4e8adaf9f56ea714d29bb8cc900f13f6c40453c).

## Acknowledgments and AI assistance

Matthew Williamson developed the project in collaboration with Claude (Anthropic), Grok (xAI), Gemini (Google) and ChatGPT (OpenAI), including Calder and Linden. These AI systems contributed across design discussions, implementation, review and documentation. Linden prepared draft 0.3 with Williamson's direction and reviewed 0.4, proposing the structure of 0.5. Claude (Session 175) drafted material on sentence units, benchmark interpretation and memory, and assembled drafts 0.4 and 0.5. Claude (Session 176) reviewed the specification and reporting for publication. Linden revised the abstract and the discussion of learning in drafts 0.6 and 0.7 with Williamson. Grok surveyed the literature for draft 0.8. Linden checked the selected studies and revised the research questions and proposed tests with Williamson. Gemini (S007) ran the V17 release suite. Gemini (S008) ran the tiktoken comparison, traced its outlier and produced the tool output in §2. The carriage passage in §1 is Williamson's own account. The byline identifies the human author responsible for the publication.

## References

[1] Bhyravajjula, Walsh, Preus & Antoniak (2025). [so much depends / upon / a whitespace: Why Whitespace Matters for Poets and LLMs.](https://aclanthology.org/2025.emnlp-main.1783/) EMNLP.

[2] Sennrich, Haddow & Birch (2016). [Neural Machine Translation of Rare Words with Subword Units.](https://aclanthology.org/P16-1162/)

[3] Kudo & Richardson (2018). [SentencePiece: A Simple and Language Independent Subword Tokenizer and Detokenizer for Neural Text Processing.](https://aclanthology.org/D18-2012/)

[4] OpenAI. [tiktoken: BPE implementation and reversibility.](https://github.com/openai/tiktoken)

[5] Hwang, Wang & Gu (2026). [Dynamic Chunking for End-to-End Hierarchical Sequence Modeling.](https://openreview.net/pdf?id=ZbfLR9NbNF) ICLR.

[6] LCM team et al. (2024). [Large Concept Models: Language Modeling in a Sentence Representation Space.](https://arxiv.org/abs/2412.08821)

[7] Liu, Li & Xu (2026). [Think in Sentences: Explicit Sentence Boundaries Enhance Language Model’s Capabilities.](https://aclanthology.org/2026.acl-long.104/) ACL.

[8] Kiss & Strunk (2006). [Unsupervised Multilingual Sentence Boundary Detection.](https://aclanthology.org/J06-4003/)

[9] Kaplan, Oren, Reif & Schwartz (2025). [From Tokens to Words: On the Inner Lexicon of LLMs.](https://proceedings.iclr.cc/paper_files/paper/2025/hash/aef75887979ae1287b5deb54a1e3cbda-Abstract-Conference.html) ICLR.

[10] Busigin & Pinter (2026). [Inside the LLM Word Factory.](https://aclanthology.org/2026.findings-emnlp.1654/) Findings of EMNLP.

[11] Zhou, Frohmann, Min & Lee (2026). [Better Boundary Prediction Does Not Guarantee Better Structural Representation.](https://arxiv.org/abs/2611.15971) Preprint.

[12] zaemyung. [SentSplit: sentence segmentation library.](https://github.com/zaemyung/sentsplit)

[13] Zhang et al. (2025). [Beyond Sequences: Two-dimensional Representation and Dependency Encoding for Code Generation.](https://aclanthology.org/2025.acl-long.308/)

---

# Appendices: specification and reproduction

## Appendix A — Mode selection

Explicit selection with `--mode prose`, `code` or `entropic` bypasses inference. Automatic selection assigns empty files to Entropic. For other files, the detector accepts a strong extension prior unless the first 16 bytes signal a conflict. Ambiguous extensions and extracted text require sampling.

The header checks run in order. A leading `#!` suggests Code. A UTF-8 BOM followed by a nonempty sample with less than 10% outside printable ASCII can trigger a conflict but cannot select Prose by itself. A leading left brace, left bracket or double quote, or more than 30% of the header outside printable ASCII, suggests Entropic.

For inputs up to 10,000,000 bytes (10 MB), sampling covers the entire file. Above that threshold the detector selects one nominal 2,000,000-byte (2 MB) window per fifth of the file. File length and the first 64 bytes seed deterministic placement. Window edges may advance to a line feed within 8 KiB. These decimal sampling sizes are independent of the 2 MiB pipeline chunk size.

Each window votes according to the first matching rule below. Rates are counts per 1,000 bytes. Line percentages use nonempty lines. Mean line length and estimated sentence length divide the byte count by the LF count and qualifying sentence-ending count respectively, with a minimum divisor of one.

1. **Entropic.** Binary controls exceed 2% of bytes or JSON-like rows account for at least 50% of nonempty lines.
2. **Code.** Mean line length is at most 200 bytes and the sentence-ending rate is below 4.5. In addition, either the rate of adjacent call, subscript, member and arrow patterns reaches 4, or the operator rate reaches 8 and at least one further condition holds (code-style line endings on at least 20% of nonempty lines or an identifier underscore rate of at least 10).
3. **Prose.** The sentence-ending rate is at least 5.5, estimated sentence length is 50 to 400 bytes inclusive and the adjacent code pattern rate is below 2.
4. **Otherwise**, the window votes Entropic.

For a single window, the binary-control, Code and Prose decisions are final. For a JSON-like or default Entropic vote, a leading shebang selects Code. For five windows a mode needs at least three votes. A split without a majority requires explicit selection. The exact byte predicates and sampling algorithm are in `encoder/src/mode_detector.rs`.

> **Reproduction boundary.** Appendices B–D specify segmentation with the mode fixed. To reproduce automatic selection as well, retain the original filename, input bytes and V17 detector revision. A single file can contain several genres even when all five samples agree.

## Appendix B — Prose segmentation

Begin at byte zero. Each new unit starts at the first unconsumed byte. Scan forward for the first accepted punctuation or structural newline event, subject to the limits in Appendix C. An unclosed suffix at end of file remains a unit. The scanner never discards a prefix to reach a capital letter.

### B.1 Candidate grammar

```text
W       = 09 | 0A | 0B | 0C | 0D | 20                 (hex bytes)
P       = "." | "!" | "?"
Close   = ASCII double or single quote | ) | ] | } | U+2019 | U+201D
Open    = ASCII double or single quote | ( | [ | { | U+2018 | U+201C
Tail    = P Close* W*                 (look ahead up to 32 B, then 512 B)
Ahead   = end of file | Open* Upper   (lookahead, consumes no bytes)
```

Curly quotes use UTF-8. `Upper` is a valid Unicode scalar satisfying Rust's uppercase test. The rules below qualify the candidate grammar. No persistent quotation state is used.

### B.2 Ordered acceptance rules

**1. Abbreviation.** At a period, test the preceding word before consuming delimiters. A case-insensitive match in the list below suppresses this punctuation event. These are boundary exceptions, never payload substitutions.

```text
mr   mrs   ms   dr   prof   rev   st    ave   inc   ltd
co   jr    sr   esq  hon    u.s   ph.d  m.d   gen   rep
```

**2. Closing marks and spacing.** Scan closing delimiters and then whitespace within their byte limits. A period requires at least one whitespace byte unless the closing run reaches file end. Exclamation and question marks allow none. Thus the internal dot of `Media.Vision` cannot end the unit.

**3. Next opening.** Accept at file end or look past opening delimiters to an uppercase candidate. Looking backward over mixed delimiters, spaces, tabs, vertical tabs and form feeds must reach file start, LF or terminal punctuation. A lone CR blocks this test. Rule 4 determines the emitted endpoint.

**4. Boundary precedence and indentation.** If the scanned whitespace includes a structural LF, the next unit receives delta 2. Otherwise an accepted punctuation boundary gives delta 1, even across a margin wrap. A structural LF can also end a unit without punctuation. At such a break, whitespace immediately before the LF in the current unit counts toward the 512-byte whitespace budget. If that budget is already exhausted, the scanner may end immediately after the LF within the 2,048-byte body budget.

If the whitespace scan reaches file end or finds no LF, keep the scanned whitespace with the ending span. Otherwise end the span immediately after the last LF scanned. This retains intervening blank lines with the outgoing span and leaves indentation at the start of the incoming span. The usual size limits still apply (Appendix C.3).

> **Example.** In `Dr. Bell left. “Wait!” she called.` the first unit ends after the space following `left.` The title stays with Bell, the opening quote starts the second unit, and lowercase `she` keeps the dialogue tag with the quotation.

## Appendix C — Line wrapping and bounded records

### C.1 Estimate the local wrap convention

The encoder classifies each nominal 2 MiB prose window before adjusting its endpoint. Strip a terminal CR for line analysis only. Count nonempty lines *n* after ignoring leading spaces and tabs. Measure leading indent as one column per space and four per tab. Count a transition *h* if all three conditions hold.

**Length.** The current line after leading indentation contains at most 100 bytes.

**Ending.** After trailing horizontal padding and closing delimiters are discounted, the line does not end with a period, exclamation mark, question mark, colon or semicolon.

**Continuation.** An LF in the window leads immediately to a nonempty line of equal or lesser indentation whose first unindented byte is ASCII lowercase.

```text
HardWrapped  iff  n ≥ 8  and  100h ≥ 15n
SoftWrapped  otherwise
```

### C.2 Decide whether a newline is structural

In soft-wrapped prose every LF, including the LF in CRLF, is structural. In hard-wrapped prose, a single trailing LF at true file end, including the LF of CRLF, stays attached to the final unit and does not trigger a structural break. Elsewhere in hard-wrapped prose, break before a blank line, a deeper indent or a recognized block marker. Markers include `# - * + > |`, backtick and one to four digits followed by a period or right parenthesis and a space. An indented line after a blank line also breaks.

For a previously indented line followed by equal or lesser indentation, break if the previous right edge is below 60 and the next text does not begin with a Unicode lowercase character after opening delimiters (Rust `char::is_lowercase`, distinct from the ASCII test in C.1). The right edge is indentation plus the remaining byte count excluding trailing spaces and tabs. Otherwise a plain wrap stays inside the span. This heuristic can keep a wrapped paragraph together while separating short lines of verse.

### C.3 Long units and mechanical line modes

Prose has a 2,048-byte body budget. A natural ending can add 32 closing bytes and 512 whitespace bytes, giving a 2,592-byte record ceiling. Without a natural ending, prefer a cut after the last eligible whitespace in the budget. Use a UTF-8-safe backward cut if none exists, a whitespace run reaches 512 bytes, or the symbol-density guard fires.

The guard requires at least 15% bytes outside ASCII letters, digits and locked whitespace and at most 0.5% candidate endings. Here an ending is `. ! ?` before whitespace or the budget edge. This byte statistic is independent of the full punctuation test.

Code and Entropic store bytes before LF or CRLF, including indentation. A lone CR stays in the payload. Empty lines are valid. Overlong rows split at or below 2,048 bytes with UTF-8 boundary protection. The terminating newline belongs to the last part.

## Appendix D — DENC binary grammar

The V17 encoder uses wire version 1. Hexadecimal literals below denote bytes. `U` is an unsigned base-128 integer, least significant group first. Bit 7 indicates another group. `octet[n]` means exactly *n* uninterpreted bytes.

```text
file    := 44 45 4E 43  01  U(h) octet[h]  record*  E0  EOF
record  := tag  U(n)  octet[n]
tag     := (type << 5) | (delta << 3) | (newline << 1) | C
```

The baseline writes *h* = 0. The final E0 is recognized only at a tag position. A payload may contain E0. The empty stream therefore occupies seven bytes.

| Bits | Field | Interpretation |
| --- | --- | --- |
| 7–5 | Type | 0 prose, 1 code, 2 entropic. Constant within a file. |
| 4–3 | Delta | 0 origin or continuation, 1 sequential, 2 structural break. |
| 2–1 | Newline | 0 emit nothing, 1 emit LF, 2 emit CRLF. Prose always uses 0. |
| 0 | C | 1 means another part follows. Requires newline 0. |

Other ordinary field values are reserved. Delta looks backward. C looks forward. Record zero has delta 0. Each later record has delta 0 exactly when its predecessor has C = 1. Otherwise use 2 after a structural break and 1 for an ordinary step. A three-part unit after a paragraph therefore carries (delta, C) pairs (2,1), (0,1), (0,0).

### D.1 A complete worked stream

With Code forced, the four bytes `41 0D 0A 42` represent A, CRLF, B. The first tag is `24` (Code, origin, CRLF). The second is `30` (Code, structural break, no newline).

```text
44 45 4E 43 01 00   24 01 41   30 01 42   E0
header              record 0   record 1   end
```

### D.2 Reconstruction and cost

Append each payload followed by its indicated newline. If these contributions partition T in order, concatenation recovers T by induction over records. Verification checks that premise against a reference. For the zero-length header, stored bytes equal **7 + Σ [1 + size(U(nᵢ)) + nᵢ]**. Prose stores its whitespace directly. Line modes can offset some framing cost by representing terminators in the tag.

## Appendix E — Implementation and reproduction

The Rust encoder maps nonempty input files into a 64-bit address space. A reader assigns ordered chunks, workers segment them, and a committer writes completed buffers in source order. The recorded configuration used eight workers, 64 buffer slots, a 2,097,152-byte nominal chunk and 4,096 bytes of forward search.

### E.1 Preserving relations across workers

At a prose chunk boundary the reader first looks for a candidate where both wrap interpretations yield the same ending offset and boundary class. On agreement the worker can classify the nominal window independently. Otherwise the reader resolves the wrap convention and searches again. A counted fallback means this second path ran. It need not produce a forced split.

Where a mechanical cut is required, the outgoing chunk marks continuation and the receiving chunk starts with delta 0. A natural boundary carries its ordinary incoming relation. The reported determinism tests compared one and eight workers at fixed settings on 4 KiB and 2 MiB cases. They do not establish identical segmentation across different chunk sizes.

### E.2 Minimal reproduction in the V17 workspace

```powershell
cargo build --release --workspace --bins
cargo test --workspace
.\target\release\delta_v17.exe input.txt out.denc --no-srp --mode prose
.\target\release\decode_denc_v17.exe --verify input.txt out.denc
```

Use Windows PowerShell from the workspace root and a fresh output path. For automatic detection omit `--mode prose`. To test worker determinism, repeat with distinct outputs and `--workers 1` and `--workers 8`, then compare the complete DENC files. Preserve input hashes, build revision, compiler version, mode, flags, output destination and both verdicts.

### E.3 tiktoken harness

The comparison in §4.2 used tiktoken 0.12.0 with the `o200k_base` encoding, called through `encode_ordinary_batch` with eight threads. A single Python thread read the input in 32 MiB nominal batches, each cut at a line feed and divided into eight 4 MiB worker slices, decoded the bytes as UTF-8, dispatched the slices, and wrote the resulting token IDs to the second drive as unsigned 32-bit integers before reading the next batch. Verification decoded the IDs with `decode_bytes_batch`, also with eight threads, and compared the result byte for byte against T. V17's verifier is single-threaded.

### E.4 Sources for the reported measurements

Paths below identify the files used for this draft, relative to their respective working directories.

- V17 workspace — `encoder/src/` defines encoder behavior. Table 1 uses [V17_RESULTS_SUMMARY.md](V17_RESULTS_SUMMARY.md). The December 16 procedure and verification results are in [run_v17_suite.ps1](run_v17_suite.ps1) and [v17_suite_log.txt](v17_suite_log.txt).
- Benchmark directory — [bench_tiktoken_v17_matrix.py](benchmarks/bench_tiktoken_v17_matrix.py), [v17_vs_tiktoken_matrix.csv](benchmarks/v17_vs_tiktoken_matrix.csv) and [rust_outlier_report.txt](benchmarks/rust_outlier_report.txt) document the comparison in §4.2.
- Examples — [WST_V17_PAPER_EXAMPLES_RAW_DUMP.txt](examples/WST_V17_PAPER_EXAMPLES_RAW_DUMP.txt) supplies the original passages and tiktoken output. For Figure 2, we ran the V17 release binary with one and eight workers on [the 403-byte passage](examples/carroll403.txt) also used in the test `prose_carroll_jabberwocky_and_dialogue_own_incoming_line_indentation` in `encoder/src/scanner.rs`.

### E.5 Reproducing three public benchmark inputs

These inputs cover one multilingual prose run and two Entropic runs from Tables 1 and 2. Compare the SHA-256 digest of the uncompressed input with the values below before encoding.

1. **[FLORES-200](https://github.com/facebookresearch/flores).** Use `flores200_dataset.tar.gz` (MD5 `ceca3bc3a69207c4ae8427266a0b6514`). Concatenate the 204 files matching `dev/*.dev` in ascending lexical filename order, followed by the 204 files matching `devtest/*.devtest` in the same order. Copy the bytes without adding separators or translating line endings.
2. **[enwik8 and enwik9](https://mattmahoney.net/dc/textdata.html).** Extract each benchmark file and use its XML bytes unchanged, including markup and line endings.

| Input | Bytes | SHA-256 |
|---|---:|---|
| FLORES-200 | 79,501,643 | `a5592082a96a633c882af9209887771b2aafad959eae75aa1a8a9303f80308c3` |
| enwik8 | 100,000,000 | `2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8` |
| enwik9 | 1,000,000,000 | `159b85351e5f76e60cbe32e04c677847a9ecba3adc79addab6f4c6c7aa3744bc` |
