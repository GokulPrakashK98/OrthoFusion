import os
import re
import h5py
import time
import torch
import argparse
from Bio import SeqIO
from transformers import T5Tokenizer, T5EncoderModel



# ------------------  Config -----------------------------
MAX_SEQ_LENGTH = 1500  # if a protein has ≤1500 residues, do it in one shot
CHUNK_SIZE     = 1024  # otherwise, split into 1024‐residue chunks
OVERLAP        = 100   # with 100 residues of overlap between chunks


# ------------------ Embedding functions -----------------
def split_sequence(seq, chunk_size, overlap):
    """Split the long sequences based on chunksize"""

    chunks = []
    start = 0
    length = len(seq)
    while start < length:
        end = start + chunk_size
        if end >= length:
            end = length
        chunks.append(seq[start:end])
        if end == length:
            break
        start = end - overlap
    return chunks


def embed_prott5(seqs, device, model_dir):
    """
    Create embeddings using protT5 model
    seqs: list of (record_id, sequence string)
    returns: dict record_id → numpy embedding
    """
    # load tokenizer & model once
    tokenizer = T5Tokenizer.from_pretrained(model_dir, do_lower_case=False)
    model = T5EncoderModel.from_pretrained(model_dir).to(device)
    model.float()
    model.eval()

    out = {}
    for rec_id, seq in seqs:
        #if seq is shorter than 1500, process in one go
        if len(seq) <= MAX_SEQ_LENGTH:
            # tokenize with spaces → “A B C …” plus prefix:
            toks = tokenizer(
                "<AA2fold> " + " ".join(seq),
                add_special_tokens=True,
                padding="longest",
                return_tensors="pt"
            ).to(device)

            with torch.no_grad():
                reprs = model(input_ids=toks.input_ids, attention_mask=toks.attention_mask)

            emb = reprs.last_hidden_state[:, 1:-1, :].mean(dim=1).squeeze(0)
            out[rec_id] = emb.float().cpu().numpy()

            # free GPU buffers
            del reprs, emb, toks
            torch.cuda.empty_cache()
            continue

        # else split in 1024 parts with 100 overlap 
        windows = split_sequence(seq, CHUNK_SIZE, OVERLAP)
        window_embs = []

        for chunk in windows:
            toks = tokenizer(
                "<AA2fold> " + " ".join(chunk),
                add_special_tokens=True,
                padding="longest",
                return_tensors="pt"
            ).to(device)

            with torch.no_grad():
                reprs = model(input_ids=toks.input_ids, attention_mask=toks.attention_mask)
            emb = reprs.last_hidden_state[:, 1:-1, :].mean(dim=1).squeeze(0)  # [1024]
            window_embs.append(emb)

            del reprs, emb, toks
            torch.cuda.empty_cache()

        # pool all chunks (mean)
        stacked   = torch.stack(window_embs, dim=0)  # [n_windows, 1024]
        final_emb = stacked.mean(dim=0)              # [1024]
        out[rec_id] = final_emb.float().cpu().numpy()

        del window_embs, final_emb
        torch.cuda.empty_cache()

    return out


def main(fasta_in, h5_out, model_dir, max_records):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if max_records is not None:
        max_records = int(max_records)

    # read sequences
    seqs = []
    for i, rec in enumerate(SeqIO.parse(fasta_in, "fasta")):
        if (max_records is not None) and (i >= max_records):
            break
        seqs.append((rec.id, str(rec.seq)))
    print(f"Embedding {len(seqs)} proteins on {device}")

    t0 = time.time()
    embeddings = embed_prott5(seqs, device, model_dir)
    print(f"Done encoding in {time.time()-t0:.1f}s, avg { (time.time()-t0)/len(seqs):.2f}s/seq")

    # save to HDF5
    with h5py.File(h5_out, "w") as h:
        for prot, vec in embeddings.items():
            h.create_dataset(prot, data=vec)
    print("Saved →", h5_out)



if __name__=="__main__":
    parser = argparse.ArgumentParser(description="Generate ProtT5 embeddings for given FASTA file")
    parser.add_argument("--fasta", help="input FASTA of AA sequences")
    parser.add_argument("--h5",    help="output .h5 file")
    parser.add_argument("--model_dir", type=str, required=True, help="path to ProtT5 model")
    parser.add_argument("--max",  type=int, default=None, help="only first N records (for benchmarking)")
    args = parser.parse_args()

    start_time = time.time()
    main(
        fasta_in=args.fasta, 
        h5_out=args.h5, 
        model_dir=args.model_dir, 
        max_records=args.max
    )
    print(f"Total time taken: {time.time() - start_time:.3f} seconds")

