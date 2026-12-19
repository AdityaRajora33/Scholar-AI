"""Pre-bundled benchmark papers for instant 1-click demonstration without external downloads."""
from __future__ import annotations

from papers import Paper

DEMO_PAPERS = {
    "demo-attention": Paper(
        id="demo-attention",
        title="Attention Is All You Need",
        year=2017,
        authors=["Ashish Vaswani", "Noam Shazeer", "Niki Parmar", "Jakob Uszkoreit", "Llion Jones", "Aidan N. Gomez", "Lukasz Kaiser", "Illia Polosukhin"],
        url="https://arxiv.org/abs/1706.03762",
        pdf_url="https://arxiv.org/pdf/1706.03762",
        abstract=(
            "The dominant sequence transduction models are based on complex recurrent or convolutional neural networks "
            "that include an encoder and a decoder. The best performing models also connect the encoder and decoder through "
            "an attention mechanism. We propose a new simple network architecture, the Transformer, based solely on attention "
            "mechanisms, dispensing with recurrence and convolutions entirely. Experiments on two machine translation tasks "
            "show these models to be superior in quality while being more parallelizable and requiring significantly less time to train. "
            "Our model achieves 28.4 BLEU on the WMT 2014 English-to-German translation task, improving over the existing best results, "
            "including ensembles, by over 2 BLEU. On the WMT 2014 English-to-French translation task, our model establishes a new "
            "single-model state-of-the-art BLEU score of 41.8 after training for 3.5 days on eight GPUs, a small fraction of the training "
            "costs of the best models from the literature."
        ),
        text=(
            "Title: Attention Is All You Need\n\n"
            "Abstract: The dominant sequence transduction models are based on complex recurrent or convolutional neural networks "
            "that include an encoder and a decoder. The best performing models also connect the encoder and decoder through an attention mechanism. "
            "We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely. "
            "Experiments on two machine translation tasks show these models to be superior in quality while being more parallelizable and requiring significantly less time to train.\n\n"
            "1. Introduction: Recurrent neural networks, long short-term memory (LSTM) and gated recurrent (GRU) neural networks in particular, have been firmly established "
            "as state of the art approaches in sequence modeling and transduction problems such as language modeling and machine translation. "
            "Recurrent models typically factor computation along the symbol positions of the input and output sequences. Aligning the positions to steps in computation time, "
            "they generate a sequence of hidden states h_t, as a function of the previous hidden state h_{t-1} and the input for position t. "
            "This inherently sequential nature precludes parallelization within training examples, which becomes critical at longer sequence lengths, as memory constraints "
            "limit batching across examples. Attention mechanisms have become an integral part of compelling sequence modeling and transduction models in various tasks, "
            "allowing modeling of dependencies without regard to their distance in the input or output sequences. In all but a few cases however, such attention mechanisms "
            "are used in conjunction with a recurrent network.\n\n"
            "2. Background: The goal of reducing sequential computation also forms the foundation of the Extended Neural GPU, ByteNet and ConvS2S, all of which use convolutional "
            "neural networks as basic building blocks, computing hidden representations in parallel for all input and output positions. In these models, the number of operations "
            "required to relate signals from two arbitrary input or output positions grows in the distance between positions, linearly for ConvS2S and logarithmically for ByteNet. "
            "This makes it more difficult to learn dependencies between distant positions. In the Transformer this is reduced to a constant number of operations, albeit at the cost "
            "of reduced effective resolution due to averaging attention-weighted positions, an effect we counteract with Multi-Head Attention.\n\n"
            "3. Model Architecture: Most competitive neural sequence transduction models have an encoder-decoder structure. Here, the encoder maps an input sequence of symbol "
            "representations (x_1, ..., x_n) to a sequence of continuous representations z = (z_1, ..., z_n). Given z, the decoder then generates an output sequence "
            "(y_1, ..., y_m) of symbols one element at a time. At each step the model is auto-regressive, consuming the previously generated symbols as additional input when generating the next. "
            "The Transformer follows this overall architecture using stacked self-attention and point-wise, fully connected layers for both the encoder and decoder. "
            "Encoder: The encoder is composed of a stack of N = 6 identical layers. Each layer has two sub-layers. The first is a multi-head self-attention mechanism, and the second is "
            "a simple, position-wise fully connected feed-forward network. We employ a residual connection around each of the two sub-layers, followed by layer normalization. "
            "Decoder: The decoder is also composed of a stack of N = 6 identical layers. In addition to the two sub-layers in each encoder layer, the decoder inserts a third sub-layer, "
            "which performs multi-head attention over the output of the encoder stack. We also modify the self-attention sub-layer in the decoder stack to prevent positions from attending to subsequent positions.\n\n"
            "3.2 Attention: An attention function can be described as mapping a query and a set of key-value pairs to an output, where the query, keys, values, and output are all vectors. "
            "The output is computed as a weighted sum of the values, where the weight assigned to each value is computed by a compatibility function of the query with the corresponding key. "
            "We call our particular attention 'Scaled Dot-Product Attention'. The input consists of queries and keys of dimension d_k, and values of dimension d_v. "
            "We compute the dot products of the query with all keys, divide each by sqrt(d_k), and apply a softmax function to obtain the weights on the values: "
            "Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V. "
            "Multi-Head Attention allows the model to jointly attend to information from different representation subspaces at different positions: "
            "MultiHead(Q, K, V) = Concat(head_1, ..., head_h) W^O where head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V).\n\n"
            "4. Why Self-Attention: One aspect is the total computational complexity per layer. Another is the amount of computation that can be parallelized, measured by the minimum number "
            "of sequential operations required. The third is the path length between long-range dependencies in the network. Learning long-range dependencies is a key challenge in many sequence "
            "transduction tasks. Self-attention layers connect all positions with a constant number of sequentially executed operations, whereas a recurrent layer requires O(n) sequential operations. "
            "In terms of computational complexity, self-attention layers are faster than recurrent layers when the sequence length n is smaller than the representation dimensionality d.\n\n"
            "5. Training & Results: We trained on the standard WMT 2014 English-German dataset consisting of about 4.5 million sentence pairs. On the WMT 2014 English-to-German translation task, "
            "the big transformer model outperforms the best previously reported models (including ensembles) by more than 2.0 BLEU, establishing a new state-of-the-art BLEU score of 28.4. "
            "On the WMT 2014 English-to-French translation task, our big model achieves a BLEU score of 41.0, outperforming all previously published single models at 1/4 the training cost of the previous state-of-the-art model."
        ),
    ),
    "demo-rag": Paper(
        id="demo-rag",
        title="Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
        year=2020,
        authors=["Patrick Lewis", "Ethan Perez", "Aleksandra Piktus", "Fabio Petroni", "Vladimir Karpukhin", "Naman Goyal", "Heinrich Küttler", "Mike Lewis", "Wen-tau Yih", "Tim Rocktäschel", "Sebastian Riedel", "Douwe Kiela"],
        url="https://arxiv.org/abs/2005.11401",
        pdf_url="https://arxiv.org/pdf/2005.11401",
        abstract=(
            "Large pre-trained language models have been shown to store factual knowledge in their parameters, and achieve "
            "state-of-the-art results when fine-tuned on downstream NLP tasks. However, their ability to access and precisely "
            "manipulate knowledge is still limited, and they often struggle on knowledge-intensive tasks. Furthermore, "
            "deciding where their knowledge comes from and hallucination remains open challenges. In this work, we develop a "
            "general-purpose fine-tuning recipe for retrieval-augmented generation (RAG), which combines pre-trained "
            "parametric memory with non-parametric (retrieved) memory. We introduce RAG-Sequence and RAG-Token models, evaluating "
            "them across open-domain QA, question generation, and fact verification."
        ),
        text=(
            "Title: Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks\n\n"
            "Abstract: Large pre-trained language models have been shown to store factual knowledge in their parameters, and achieve "
            "state-of-the-art results when fine-tuned on downstream NLP tasks. However, their ability to access and precisely manipulate knowledge "
            "is still limited, and they often struggle on knowledge-intensive tasks. Furthermore, deciding where their knowledge comes from and "
            "hallucination remains open challenges. In this work, we develop a general-purpose fine-tuning recipe for retrieval-augmented generation (RAG), "
            "models which combine pre-trained parametric memory with non-parametric (retrieved) memory. We introduce RAG-Sequence and RAG-Token models.\n\n"
            "1. Introduction: Pre-trained neural language models learn a substantial amount of in-depth world knowledge from data without any explicit "
            "supervision. While this parametric memory is impressive, it has noticeable downsides: it cannot easily expand or revise its memory, "
            "it cannot straightforwardly provide insight into its predictions, and it may produce hallucinations. Hybrid models that combine parametric memory "
            "with non-parametric (i.e. retrieval-based) memories address these issues, because knowledge can be directly updated and inspected. "
            "In this paper, we bring hybrid parametric and non-parametric memory to sequence-to-sequence (seq2seq) models, where a pre-trained bi-encoder "
            "(Dense Passage Retriever, DPR) provides the retrieval index and a pre-trained generative seq2seq model (BART) produces the final sequence.\n\n"
            "2. Methods: RAG models leverage a non-parametric memory consisting of a dense vector index of Wikipedia passages, accessed with a pre-trained "
            "neural retriever, and a parametric memory consisting of a pre-trained seq2seq generator. We evaluate two formulations: "
            "RAG-Sequence uses the same retrieved document to generate the complete sequence, while RAG-Token can use different documents per generated token. "
            "The retriever uses Dense Passage Retrieval (DPR) which models retrieval as p(z|x) = exp(d(z)^T q(x)) where d(z) is dense representation of document z "
            "and q(x) is query representation of input x. Finding the top-k documents is a Maximum Inner Product Search (MIPS) problem, solvable in sub-linear time with FAISS.\n\n"
            "3. Generator: The generator p_theta(y_i | x, z, y_{1:i-1}) can be modeled using any seq2seq model; we use BART-large, a 400M parameter pre-trained seq2seq Transformer. "
            "When combining the retriever and generator, we marginalize over the retrieved documents: in RAG-Sequence, p(y|x) = sum_z p(z|x) prod_i p(y_i | x, z, y_{1:i-1}). "
            "In RAG-Token, p(y|x) = prod_i sum_z p(z|x) p(y_i | x, z, y_{1:i-1}).\n\n"
            "4. Experiments & Results: We experiment on Open-Domain QA (Natural Questions, WebQuestions, CuratedTREC), Abstractive QA (MS-MARCO), "
            "Jeopardy Question Generation, and Fact Verification (FEVER). On Open-Domain QA, RAG sets new state-of-the-art results, beating both parametric-only "
            "models (like T5-11B) and prior retrieve-and-read pipelines, while being much smaller. On Jeopardy generation, human evaluations reveal that "
            "RAG generations are substantially more factual and specific than pure BART. On FEVER fact verification, RAG achieves classification results within 4.3% "
            "of specialized pipeline systems while generating explanations directly."
        ),
    ),
}
