import sys
import random
import gzip
import numpy as np
import scipy.stats as stats
import math
import json
import os
import pyBigWig
from scipy.stats import wilcoxon
from scipy.spatial import distance
from scipy.stats import ranksums
from pyliftover import LiftOver
from scipy.stats import pearsonr, spearmanr
from statsmodels.stats.multitest import multipletests

mc_type = sys.argv[1]
target_type = sys.argv[2]
#input_chrom = sys.argv[3]
#target_gene = sys.argv[3]


hg19_len = {"chr1":249250621,"chr2":243199373,"chr3":198022430,"chr4":191154276,"chr5":180915260,"chr6":171115067,
           "chr7":159138663,"chr8":146364022,"chr9":141213431,"chr10":135534747,"chr11":135006516,"chr12":133851895,
           "chr13":115169878,"chr14":107349540,"chr15":102531392,"chr16":90354753,"chr17":81195210,"chr18":78077248,
           "chr19":59128983,"chr20":63025520,"chr21":48129895,"chr22":51304566}


def search_ATAC(position, regions):
    output_regions = []
    start, stop = 0, len(regions)-1
    while start < stop:
        middle = (start + stop) // 2
        if position > regions[middle][2]+000: start = middle + 1
        elif position < regions[middle][1]-000: stop = middle - 1
        else:
            for idx in range(start, stop+1):
                if position<regions[idx][2]+000 and position>regions[idx][1]-000:
                    output_regions.append(regions[idx])
            break
    return output_regions


def read_ATAC():
    liftover = LiftOver("hg19", "hg38")
    chroms, cCREs = ["chr"+str(idx) for idx in range(1,23)], {}
    infile = open("./datasets/snATAC/E081-DNase.macs2.narrowPeak")
    for line in infile:
        line = line.strip("\n").split()
        if len(line) < 5: continue
        if line[0] not in hg19_len.keys(): continue
        chrom, start, stop = line[0], int(line[1]), int(line[2])
        results = liftover.convert_coordinate(chrom, start)
        if len(results) == 0: continue
        hg19_chrom, start = results[0][0], results[0][1]
        if hg19_chrom != chrom: continue
        results = liftover.convert_coordinate(chrom, stop)
        if len(results) == 0: continue
        hg19_chrom, stop = results[0][0], results[0][1]
        if hg19_chrom != chrom: continue
        if chrom not in cCREs.keys(): cCREs[chrom] = []
        cCREs[chrom].append([chrom, start, stop])
    infile = open("./datasets/snATAC/E082-DNase.macs2.narrowPeak")
    for line in infile:
        line = line.strip("\n").split()
        if len(line) < 5: continue
        if line[0] not in hg19_len.keys(): continue
        chrom, start, stop = line[0], int(line[1]), int(line[2])
        results = liftover.convert_coordinate(chrom, start)
        if len(results) == 0: continue
        hg19_chrom, start = results[0][0], results[0][1]
        if hg19_chrom != chrom: continue
        results = liftover.convert_coordinate(chrom, stop)
        if len(results) == 0: continue
        hg19_chrom, stop = results[0][0], results[0][1]
        if hg19_chrom != chrom: continue
        if chrom not in cCREs.keys(): cCREs[chrom] = []
        cCREs[chrom].append([chrom, start, stop])
    for chrom in chroms:
        cCREs[chrom] = sorted(cCREs[chrom], key=lambda item: item[1])
    return cCREs


def read_expressions():
    gene_names, gene_expressions = [], {}
    infile = open("./outputs/Motif/Gene_expression/rows_metadata.csv", "r")
    line = infile.readline()
    for line in infile:
        line = line.strip("\n").split(",")
        gene_name = line[3][1:-1]
        gene_names.append(gene_name)
    print("The number of genes is " + str(len(gene_names)))
    infile = open("./outputs/Motif/Gene_expression/expression_matrix.csv", "r")
    for line in infile:
        line = line.strip("\n").split(",")
        idx = int(line[0]) - 1
        gene_name = gene_names[idx]
        FPKM_values = [float(item) for item in line[1:]]
        gene_expressions[gene_name] = FPKM_values
    return gene_expressions


def type_expressions(type_name):
    cell_types = {}
    infile = open("./datasets/brain_types/cell_types.txt", "r")
    for line in infile:
        line = line.strip("\n").split()
        cell_types[line[0]] = line[1]
    gene_names, gene_expressions = [], {}
    file_name = "./datasets/brain_types/snRNA/"+cell_types[type_name]+".txt"
    infile = open(file_name, "r")
    line = infile.readline()
    donor_names = line.strip("\n").split()[1:]
    print("The number of donors is " + str(len(donor_names)))
    for line in infile:
        line = line.strip("\n").split()
        gene_name = line[0]
        gene_names.append(gene_name)
        FPKM_values = [float(item) for item in line[1:]]
        gene_expressions[gene_name] = FPKM_values
    print("The number of genes is " + str(len(gene_names)))
    return gene_expressions


def read_SNP():
    SNPs = {}
    chr_len = chrom_length()
    infile = open("./datasets/1KGCEU_qc.bim","r")
    start,end = 0, chr_len[chrom]
    for line in infile:
        line = line.strip("\n").split("\t")
        snp_chr,snp_pos,snp_id = "chr"+line[0],int(line[3]),line[1]
        A1, A2 = line[4], line[5]
        if snp_chr != chrom or (snp_pos > end or snp_pos < start): continue
        key = snp_chr + "_" + str(snp_pos)
        element = [snp_chr,snp_pos,snp_id,A1,A2]
        SNPs[key] = element
    print("the number of SNP is %d" % len(SNPs))
    return SNPs


def read_mutations():
    sample_num, SNPs, mutations = 0, {}, []
    infile = open("./datasets/denovo_snp/denovo_mutation.txt","r")
    line = infile.readline()
    lines = line.strip("/n").split()
    for line in infile:
        line = line.strip("\n").split()
        snp_chr, snp_pos = line[0], int(line[1])
        A1, A2, gene_name = line[2], line[3], line[7]
        proband, individual = line[4], line[5]
        snp_id = snp_chr + "_" + str(snp_pos)
        if proband == "TRUE": proband = True
        else: proband = False
        item = [snp_chr, snp_pos, snp_id, A1, A2, proband, individual, gene_name]
        if gene_name not in SNPs.keys(): SNPs[gene_name] = []
        SNPs[gene_name].append(item)
        mutations.append(item)
        sample_num += 1
    print("the number of SNP is %d" % sample_num)
    print("the number of genes is %d" % len(SNPs.keys()))
    return SNPs, mutations


def read_denovo():
    expressions = type_expressions(super_type)
    gene_info, gene_promoters = read_GRCh38()
    autism_genes = read_autism_genes()
    exon_info, gene_exons = read_exon() 
    SNPs, Sequences, individuals, target_samples, exon_variants = {}, [], [], [], []
    infile = open("./datasets/denovo_snp/exon_variants.txt", "r")
    for line in infile:
        variant_type = line.strip("\n")
        #if "synonymous" in variant_type: continue
        exon_variants.append(variant_type)
    infile = open("./datasets/denovo_snp/denovo_snp.csv","r")
    line = infile.readline()
    lines = line.strip("\n").split(",")
    for line in infile:
        line = line.strip("\n").split(",")
        snp_chr, snp_pos, Sequence = line[0], int(line[1]), line[8]
        A1, A2, gene_name, gene_id = line[2], line[3], line[9].upper(), line[10]
        proband, family, sample, distance = line[6], line[5], line[7], line[11]
        Sequences.append(Sequence)
        if ("stop_gained" in Sequence or "missense" in Sequence):
            if proband == "case": target_samples.append(family) #family
        if Sequence in exon_variants:
            #if proband == "case": target_samples.append(sample)
            continue
        """              
        if snp_chr not in gene_promoters.keys(): continue
        output_genes = search_gene(snp_pos, gene_promoters[snp_chr])
        if len(output_genes) == 0: continue
        output_genes = sorted(output_genes, key=lambda item: item[1])
        if output_genes[0][1] == 0:
            results = search_exon(snp_pos, exon_info[snp_chr])
            if len(results) == 0: continue
        """
        snp_id = snp_chr + "_" + str(snp_pos)
        SNPs[snp_id] = line
        individuals.append(sample)
    Sequences = list(set(Sequences))
    target_samples = list(set(target_samples))
    print("The number of SNP is %d" % len(SNPs))
    individuals = list(set(individuals))
    print("the number of sample genes is %d" % len(target_samples))
    return SNPs, individuals, target_samples


def read_rare():
    SNPs = {}
    infile = open("./datasets/rare_snp/chr22.txt","r")
    for line in infile:
        line = line.strip("\n").split("\t")
        snp_chr, snp_pos, snp_id, freq = line[0], int(line[1]), line[2], float(line[5])
        A1, A2 = line[3], line[4]
        key = snp_chr + "_" + str(snp_pos)
        element = [snp_chr, snp_pos, snp_id, A1, A2, freq]
        SNPs[key] = element
    print("the number of SNP is %d" % len(SNPs))
    return SNPs


def read_common():
    SNPs = {}
    infile = open("./datasets/common_snp/chr22.txt","r")
    for line in infile:
        line = line.strip("\n").split("\t")
        snp_chr, snp_pos, snp_id, freq = line[0], int(line[1]), line[2], float(line[5])
        A1, A2 = line[3], line[4]
        key = snp_chr + "_" + str(snp_pos)
        element = [snp_chr, snp_pos, snp_id, A1, A2, freq]
        SNPs[key] = element
    print("the number of SNP is %d" % len(SNPs))
    return SNPs


def search_mutation(position, mutations):
    output_mutations = []
    start, stop = 0, len(mutations)
    while start < stop:
        middle = (start + stop) // 2
        if position > mutations[middle][1]+1000: start = middle + 1
        elif position < mutations[middle][1]-1000: stop = middle - 1
        else:
            for idx in range(start, stop):
                if position<mutations[idx][1]+1000 and position>mutations[idx][1]-1000:
                    output_mutations.append(mutations[idx])
            break
    return output_mutations


def search_exon(position, regions):
    output_regions = []
    start, stop = 0, len(regions)-1
    while start <= stop:
        middle = (start + stop) // 2
        if position > regions[middle][2]+1000: start = middle + 1
        elif position < regions[middle][1]-1000: stop = middle - 1
        else:
            for idx in range(start, stop+1):
                if position<regions[idx][2]+1000 and position>regions[idx][1]-1000:
                    output_regions.append(regions[idx])
            break
    return output_regions


def read_exon():
    exon_info, gene_exons = {}, {}
    infile = open("./datasets/Homo_sapiens.GRCh38.110.gtf","r")
    for line in infile:
        if line[0] == "#": continue
        line = line.strip("\n").split()
        chrom = "chr"+line[0]
        if len(chrom) > 5: continue
        if line[2] != "exon": continue
        start, stop = int(line[3]), int(line[4])
        if "gene_name" not in line: continue
        gene_name = line[line.index("gene_name")+1][1:-2]
        exon_name = line[line.index("exon_id")+1][1:-2]
        if chrom not in exon_info.keys(): exon_info[chrom] = []
        exon_info[chrom].append([exon_name, start, stop])
        if gene_name not in gene_exons.keys(): gene_exons[gene_name] = []
        gene_exons[gene_name].append([exon_name, start, stop])
    for chrom in exon_info.keys():
        exon_info[chrom] = sorted(exon_info[chrom], key=lambda item:item[1])
    for gene_name in gene_exons.keys():
        gene_exons[gene_name] = sorted(gene_exons[gene_name], key=lambda item:item[1])
    print("The number of genes is " + str(len(gene_exons)))
    return exon_info, gene_exons


def read_SPARK():
    gene_info, gene_promoters = read_GRCh38()
    exon_info = read_exon()
    SNPs, target_samples, variants, num_common = {}, [], {}, 0
    infile = open("./datasets/SPARK_snp/autism_snp.csv","r")
    line = infile.readline()
    for line in infile:
        line = line.strip("\n").split(",")
        variant = line[3][1:-1].split("_")
        snp_chr, snp_pos = variant[0], int(variant[1])
        A1, A2 = variant[2], variant[3]
        sample, snp_type, proband, CADD = line[4][1:-1], line[6][1:-1], line[9][1:-1], float(line[8])
        gene_name, exon_type = line[5][1:-1].split(";"), line[7][1:-1]
        if exon_type == "stopgain" or exon_type == "nonsynonymous_SNV":
            if proband == "proband": target_samples.append(sample)
        if snp_type == "exonic": continue 
        if len(A1) > 1 or len(A2) > 1: continue
        try: phastCons46 = float(line[12])
        except: phastCons46 = 0
        try: phyloP46 = float(line[13])
        except: phyloP46 = 0
       
        if proband == "proband": proband = "case"
        elif proband == "sibling": proband = "control"
        snp_id = snp_chr + "_" + str(snp_pos)
        if sample not in variants.keys(): variants[sample] = []
        element = [snp_chr, snp_pos, A1, A2, sample, proband, gene_name, phastCons46, phyloP46]
        variants[sample].append(element)
    for sample in variants.keys():
        for idx,item in enumerate(variants[sample]):
            snp_chr, snp_pos, proband, phastCons46, phyloP46 = item[0], item[1], item[5], item[7], item[8]
            snp_id = snp_chr + "_" + str(snp_pos)
            if phyloP46 > 2.0: conservation = 1 #promoter 8.0
            elif phastCons46 > 0.2: conservation = 1 #promoter 0.8
            else: conservation = 0
            #if phyloP46 > 9.0 or phastCons46 > 0.9: conservation = 0
            if snp_id in SNPs.keys(): del SNPs[snp_id]
            else: SNPs[snp_id] = [item[0], item[1], item[2], item[3], item[4], item[5], item[6], CADD, conservation]
    print("the number of SNP is %d" % len(SNPs))
    return SNPs, target_samples


def read_SSC():
    gene_info, gene_promoters = read_GRCh38()
    exon_info, gene_exons = read_exon()
    SNPs, target_samples, variants, num_common = {}, [], {}, 0
    infile = open("./datasets/SSC_snp/SSC_snp.txt","r")
    line = infile.readline()
    for line in infile:
        line = line.strip("\n").split(",")
        variant = line[2].split("_")
        try: snp_chr, snp_pos = variant[0], int(variant[1])
        except: continue
        A1, A2 = variant[2], variant[3]
        sample, snp_type, proband, CADD = line[3], line[5], line[8], float(line[7])
        gene_name, exon_type = line[4].split(";"), line[6]
        family = sample.split(".")[0]
        if exon_type == "stopgain" or exon_type == "nonsynonymous_SNV":
            if proband == "Proband": target_samples.append(sample)
        #if snp_type == "exonic": continue
        if len(A1) > 1 or len(A2) > 1: continue
        try: phastCons46 = float(line[9])
        except: phastCons46 = 0
        try: phyloP46 = float(line[10])
        except: phyloP46 = 0
        if proband == "Proband": proband = "case"
        elif proband == "Sibling": proband = "control"
        snp_id = snp_chr + "_" + str(snp_pos)
        if sample not in variants.keys(): variants[sample] = []
        element = [snp_chr, snp_pos, A1, A2, sample, proband, gene_name, phastCons46, phyloP46]
        variants[sample].append(element)
    for sample in variants.keys():
        for idx,item in enumerate(variants[sample]):
            snp_chr, snp_pos, proband, phastCons46, phyloP46 = item[0], item[1], item[5], item[7], item[8]
            snp_id = snp_chr + "_" + str(snp_pos)
            if phyloP46 > 2.0: conservation = 1
            elif phastCons46 > 0.2: conservation = 1
            else: conservation = 0
            #if phyloP46 > 9.0 or phastCons46 > 0.9: conservation = 0
            if snp_id in SNPs.keys(): del SNPs[snp_id]
            else: SNPs[snp_id] = [item[0], item[1], item[2], item[3], item[4], item[5], item[6], CADD, conservation]
    target_samples = list(set(target_samples))
    print("the number of SNP is %d" % len(SNPs))
    return SNPs, target_samples


def read_taxonomy():
    taxonomy, cell_types, sub_types  = {}, {}, {}
    infile = open("./snm3Cseq/table-S4-cell-type-taxonomy.tsv", "r")
    line = infile.readline()
    for line in infile:
        line = line.strip("\n").split("\t")
        type_idx, sub_type, major_type, cell_class, infor = line[0], line[1], line[2], line[3], line[-1]
        if "/" in major_type: major_type = major_type.replace("/","")
        taxonomy[type_idx] = [sub_type, major_type, cell_class, infor]
        if major_type not in cell_types.keys(): cell_types[major_type] = []
        cell_types[major_type].append(sub_type)
        sub_types[sub_type] = major_type
    print("The number of cell_types is " + str(len(taxonomy)))
    return taxonomy, cell_types, sub_types


def read_enhancers():
    enhancers = {}
    for type_name in ["Neuronal"]:#,"Microglia","Astrocyte","Oligo"]:#Oligo
        infile = open("./datasets/enhancers/hg38/"+type_name+"_H3K27ac.txt","r")#
        for line in infile:
            line = line.strip("\n").split()
            chrom, start, stop = line[0], int(line[1]), int(line[2])
            if chrom not in enhancers.keys(): enhancers[chrom] = []
            enhancers[chrom].append([chrom, start, stop])
        for chrom in enhancers.keys():
            enhancers[chrom] = sorted(enhancers[chrom], key=lambda item: item[1])
    return enhancers


def search_enhancer(position, regions):
    output_regions = []
    start, stop = 0, len(regions)-1
    while start <= stop:
        middle = (start + stop) // 2
        if position > regions[middle][2]+000: start = middle + 1 #3000
        elif position < regions[middle][1]-000: stop = middle - 1
        else:
            for idx in range(start, stop+1):
                if position<=regions[idx][2]+000 and position>=regions[idx][1]-000:
                    output_regions.append(regions[idx])
            break
    return output_regions


def exactly_enhancer(position, regions):
    output_regions = []
    start, stop = 0, len(regions)-1
    while start <= stop:
        middle = (start + stop) // 2
        if position > regions[middle][2]: start = middle + 1 #3000
        elif position < regions[middle][1]: stop = middle - 1
        else:
            for idx in range(start, stop+1):
                if position<=regions[idx][2] and position>=regions[idx][1]:
                    output_regions.append(regions[idx])
            break
    return output_regions


def read_promoters():
    promoters = {}
    for type_name in ["Neuronal"]:#,"Oligo","Microglia","Astrocyte"]:
        infile = open("./datasets/promoters/hg38/"+type_name+"_promoters.txt","r")
        for line in infile:
            line = line.strip("\n").split()
            chrom, start, stop = line[0], int(line[1]), int(line[2])
            if chrom not in promoters.keys(): promoters[chrom] = []
            promoters[chrom].append([chrom, start, stop])
        for chrom in promoters.keys():
            promoters[chrom] = sorted(promoters[chrom], key=lambda item: item[1])
    return promoters


def search_promoter(position, regions):
    output_regions = []
    start, stop = 0, len(regions)-1
    while start < stop:
        middle = (start + stop) // 2
        if position > regions[middle][2]: start = middle + 1
        elif position < regions[middle][1]: stop = middle - 1
        else:
            for idx in range(start, stop+1):
                if position<=regions[idx][2] and position>=regions[idx][1]:
                    output_regions.append(regions[idx])
            break
    return output_regions


def search_region(position, regions):
    output_regions = []
    start, stop = 0, len(regions)
    while start < stop:
        middle = (start + stop) // 2
        if position > regions[middle][2]+2000: start = middle + 1
        elif position < regions[middle][1]-2000: stop = middle - 1
        else:
            for idx in range(start, stop):
                if position<regions[idx][2]+2000 and position>regions[idx][1]-2000:
                    output_regions.append(regions[idx])
            break
    return output_regions


def read_phastCons():
    phastCons = {}
    liftover = LiftOver("hg19", "hg38")
    infile = open("./datasets/phastCons/phastCons100way.txt", "r")
    for line in infile:
        line = line.strip("\n").split()
        chrom, start, stop, score = line[1], int(line[2]), int(line[3]), float(line[10])
        if score < 1: continue
        results = liftover.convert_coordinate(chrom, start)
        if len(results) == 0: continue
        hg19_chrom, start = results[0][0], results[0][1]
        if hg19_chrom != chrom: continue
        results = liftover.convert_coordinate(chrom, stop)
        if len(results) == 0: continue
        hg19_chrom, stop = results[0][0], results[0][1]
        if hg19_chrom != chrom: continue        
        if chrom not in phastCons.keys(): phastCons[chrom] = []
        phastCons[chrom].append([chrom, start, stop, score])
    for chrom in phastCons.keys():
        phastCons[chrom] = sorted(phastCons[chrom], key=lambda item:item[1])
    return phastCons


def search_phastCons(position, regions):
    output_scores = []
    start, stop = 0, len(regions)
    while start < stop:
        middle = (start + stop) // 2
        if position > regions[middle][2]: start = middle + 1
        elif position < regions[middle][1]: stop = middle - 1
        else:
            for idx in range(start, stop):
                if position<regions[idx][2] and position>regions[idx][1]:
                    output_scores.append(regions[idx][3])
            break
    return output_scores


def read_GRCh38():
    gene_info,  gene_promoters = {}, {}
    infile = open("./datasets/Homo_sapiens.GRCh38.110.gtf","r")
    for line in infile:
        if line[0] == "#": continue
        line = line.strip("\n").split()
        if line[2] != "gene": continue
        gene_type, chrom, biotype = line[-1][1:-2], "chr"+line[0], line[line.index("gene_biotype")+1][1:-2]
        gene_id, gene_name, strand, start, stop = line[9][1:-2], line[13][1:-2], line[6], int(line[3]), int(line[4])
        if gene_name == "havana": continue
        if chrom not in hg19_len.keys(): continue
        if "." in gene_id: print(gene_id)
        if strand == "-": tss = int(line[4])
        else: tss = int(line[3])
        start, stop = int(line[3]), int(line[4])
        gene_info[gene_name] = [chrom, tss, start, stop, abs(stop-start+1), strand, biotype]
        gene_info[gene_id] = [chrom, tss, start, stop, abs(stop-start+1), strand, biotype]
        if chrom not in gene_promoters.keys(): gene_promoters[chrom] = []
        gene_promoters[chrom].append([gene_name, chrom, tss, start, stop, abs(stop-start+1), strand])
    for chrom in gene_promoters.keys():
        gene_promoters[chrom] = sorted(gene_promoters[chrom], key=lambda item: item[3])
    print("The number of genes is " + str(len(gene_info)))
    return gene_info, gene_promoters


def search_gene(position, regions):
    output_regions = []
    start, stop = 0, len(regions)-1
    while start <= stop:
        middle = (start + stop) // 2
        strand = regions[middle][-1]
        if strand == "+": gene_begin, gene_end = regions[middle][3]-100000, regions[middle][4]
        else: gene_begin, gene_end = regions[middle][3], regions[middle][4]+100000
        if position > gene_end: start = middle + 1
        elif position < gene_begin: stop = middle - 1
        else:
            for idx in range(start, stop+1):
                strand, TSS = regions[idx][-1], regions[idx][2]
                if strand == "+": gene_begin, gene_end = regions[idx][3]-100000, regions[idx][4]
                else: gene_begin, gene_end = regions[idx][3], regions[idx][4]+100000
                if position <= regions[idx][4] and position >= regions[idx][3]:
                    output_regions.append([regions[idx][0], 0])
                elif position < gene_end and position > gene_begin:
                    distance = abs(position-TSS)
                    output_regions.append([regions[idx][0], distance])
                    #output_regions.append([regions[idx][0], min(abs(position-regions[idx][3]), abs(position-regions[idx][4]))])
            break
    return output_regions


def multask_CH_diff(chrom):
    enhancers = read_enhancers()
    #mutations, individuals, target_samples = read_denovo()
    #mutations, target_samples = read_SPARK()
    #mutations = read_rare()
    mutations, target_samples = read_SSC()
    #mutations = read_common()
    taxonomy, cell_types, sub_types = read_taxonomy()
    type_names = sorted(cell_types[target_type])
    probands, siblings = {}, {}
    print("reading " + chrom)
    plus_ref_data = np.load("./outputs/SSC_mQTL/plus_"+mc_type+"_mQTL/"+target_type+"/reference/"+chrom+"/"+chrom+".npy",allow_pickle=True).item()
    plus_var_data = np.load("./outputs/SSC_mQTL/plus_"+mc_type+"_mQTL/"+target_type+"/variation/"+chrom+"/"+chrom+".npy",allow_pickle=True).item() 
    minus_ref_data = np.load("./outputs/SSC_mQTL/minus_"+mc_type+"_mQTL/"+target_type+"/reference/"+chrom+"/"+chrom+".npy",allow_pickle=True).item()
    minus_var_data = np.load("./outputs/SSC_mQTL/minus_"+mc_type+"_mQTL/"+target_type+"/variation/"+chrom+"/"+chrom+".npy",allow_pickle=True).item() 
    for type_idx, type_name in enumerate(type_names):
        probands[type_name], siblings[type_name], map_mqtl = [], [], {}
        print(str(type_idx) + "\t" + type_name)  
        for pos in plus_ref_data.keys():
            if pos not in plus_var_data.keys(): continue
            if len(type_names) > 1:
                ref_level, var_level = plus_ref_data[pos][type_idx], plus_var_data[pos][type_idx]
            else: ref_level, var_level = plus_ref_data[pos], plus_var_data[pos]
            diff, ab_diff = ref_level-var_level, (var_level-ref_level) / ref_level #math.log(1+ref_level+var_level)
            cpg_pos, snp_pos, strand = pos.split("_")[0], pos.split("_")[1], pos.split("_")[2]
            var_id = chrom+"_"+str(snp_pos)
            if var_id not in mutations.keys(): continue
            REF, ALT = mutations[var_id][2], mutations[var_id][3]
            item = [chrom, snp_pos, REF, ALT, cpg_pos, [[ref_level, var_level, ab_diff]], strand]
            try:
                map_mqtl[var_id][5].append([ref_level, var_level, ab_diff])
            except: map_mqtl[var_id] = item
         
        for pos in minus_ref_data.keys():
            if pos not in minus_var_data.keys(): continue
            if len(type_names) > 1:
                ref_level, var_level = minus_ref_data[pos][type_idx], minus_var_data[pos][type_idx]
            else: ref_level, var_level = minus_ref_data[pos], minus_var_data[pos]
            diff, ab_diff = var_level-ref_level, (var_level-ref_level) / ref_level
            cpg_pos, snp_pos, strand = pos.split("_")[0], pos.split("_")[1], pos.split("_")[2]
            var_id = chrom+"_"+str(snp_pos)
            if var_id not in mutations.keys(): continue
            REF, ALT = mutations[var_id][2], mutations[var_id][3]
            item = [chrom, snp_pos, REF, ALT, cpg_pos, [[ref_level, var_level, ab_diff]], strand]
            try:
                map_mqtl[var_id][5].append([ref_level, var_level, ab_diff])
            except: map_mqtl[var_id] = item
        
        os.system("mkdir ./outputs/SSC_mQTL/"+mc_type+"_mQTL/merge_difference/"+target_type)
        os.system("mkdir ./outputs/SSC_mQTL/"+mc_type+"_mQTL/merge_difference/"+target_type+"/"+type_name)
        outfile = open("./outputs/SSC_mQTL/"+mc_type+"_mQTL/merge_difference/"+target_type+"/"+type_name+"/"+chrom+".txt","w")
        proband_scores, proband_lengths = [], []
        for item in map_mqtl.values():
            effects = item[5]
            length = len(effects)
            effects = np.array(effects, dtype=np.float32)
            ref_level, var_level, effect = np.sum(effects[0:length,0]), np.sum(effects[0:length,1]), np.sum(effects[0:length,2])
            if np.sum(effects[0:length,2]>0) > 0: up_effect = np.sum(effects[0:length,2][effects[0:length,2]>0])
            else: up_effect = 0
            down_effect = abs(np.sum(effects[0:length,2][effects[0:length,2]<0]))
            effect = max(up_effect, down_effect)
            proband_scores.append(effect)
            proband_lengths.append(length)
            chrom, snp_pos = item[0], int(item[1])
            key = chrom+"_"+str(snp_pos)
             
            #proband, gene_name = mutations[key][6], mutations[key][9] #denovo snps
            proband, gene_name = mutations[key][5], mutations[key][6] #SSC and SPARK snps
            if proband == "case": proband = "Proband"
            else: proband = "Control"
            elements = [item[0],item[4],item[1],item[6],item[2],str(ref_level),item[3],str(var_level),str(effect),str(proband)]
            
            #elements = [item[0], item[4], item[1], item[6], item[2], str(ref_level), item[3], str(var_level), str(effect)]#common and rare
            outfile.write("\t".join(elements) + "\n")
        correlation = spearmanr(proband_scores, proband_lengths)
        print(type_name, len(map_mqtl), correlation)
        outfile.close()
    return probands, siblings


def extract_CH_methyl():
    enhancers = read_enhancers()
    taxonomy, cell_types, sub_types = read_taxonomy()
    target_keys = []
    """
    infile = open("./outputs/gene_network/SPARK_genes/gene_mutations/Proband/"+target_gene+".txt", "r")
    for line in infile:
        line = line.strip("\n").split()
        chrom, position = line[0], int(line[1])
        target_keys.append(chrom+"_"+str(position))
    """
    target_keys.append("chr7_70237858")
    target_keys = list(set(target_keys))
    for target_key in target_keys:
        chrom = target_key.split("_")[0]
        os.system("mkdir ./outputs/gene_network/SSC_genes/gene_mutations/"+mc_type)
        output = open("./outputs/gene_network/SSC_genes/gene_mutations/"+mc_type+"/"+target_key+".txt", "w")
        for super_type in sorted(cell_types.keys()):
            if super_type in ["MulTask","plot","PC","ASC","ODC","OPC","MGC","EC","VLMC","DG"]: continue
            plus_ref_data = np.load("./outputs/SSC_mQTL/plus_"+mc_type+"_mQTL/"+super_type+"/reference/"+chrom+"/"+chrom+".npy",allow_pickle=True).item()
            plus_var_data = np.load("./outputs/SSC_mQTL/plus_"+mc_type+"_mQTL/"+super_type+"/variation/"+chrom+"/"+chrom+".npy",allow_pickle=True).item()
            minus_ref_data = np.load("./outputs/SSC_mQTL/minus_"+mc_type+"_mQTL/"+super_type+"/reference/"+chrom+"/"+chrom+".npy",allow_pickle=True).item()
            minus_var_data = np.load("./outputs/SSC_mQTL/minus_"+mc_type+"_mQTL/"+super_type+"/variation/"+chrom+"/"+chrom+".npy",allow_pickle=True).item()
            type_names = sorted(cell_types[super_type])
            for type_idx, type_name in enumerate(type_names):
                probands, siblings, proband_scores, proband_numbers = [], [], [], []
                print(str(type_idx) + "\t" + type_name)   
                for pos in plus_ref_data.keys():
                    if pos not in plus_var_data.keys(): continue
                    if len(type_names) > 1:
                        ref_level, var_level = plus_ref_data[pos][type_idx], plus_var_data[pos][type_idx]
                    else: ref_level, var_level = plus_ref_data[pos], plus_var_data[pos]
                    cpg_pos, snp_pos, strand = pos.split("_")[0], pos.split("_")[1], pos.split("_")[2]
                    var_id = chrom+"_"+str(snp_pos)
                    if var_id != target_key: continue
                    probands.append([type_name, chrom, cpg_pos, strand, ref_level, var_level])

                for pos in minus_ref_data.keys():
                    if pos not in minus_var_data.keys(): continue
                    if len(type_names) > 1:
                        ref_level, var_level = minus_ref_data[pos][type_idx], minus_var_data[pos][type_idx]
                    else: ref_level, var_level = minus_ref_data[pos], minus_var_data[pos]
                    cpg_pos, snp_pos, strand = pos.split("_")[0], pos.split("_")[1], pos.split("_")[2]
                    var_id = chrom+"_"+str(snp_pos)
                    if var_id != target_key: continue
                    probands.append([type_name, chrom, cpg_pos, strand, ref_level, var_level])
                probands = sorted(probands, key=lambda item: item[2])
                for item in probands:
                    line = "\t".join([str(k) for k in item]) + "\n"
                    output.write(line) 
        output.close()


def read_effect(super_type, type_name):
    genome_effects = {}
    for chrom_idx in range(1,23):
        input_chrom = "chr"+str(chrom_idx)
        infile = open("./outputs/denovo_mQTL/"+mc_type+"_mQTL/up_difference/"+super_type+"/"+type_name+"/"+input_chrom+".txt")
        for line in infile:
            line = line.strip("\n").split()
            chrom, snp_pos, effect = line[0], int(line[2]), float(line[8])
            try: genome_effects[chrom+"_"+str(snp_pos)] += effect
            except: genome_effects[chrom+"_"+str(snp_pos)] = effect
        infile = open("./outputs/denovo_mQTL/"+mc_type+"_mQTL/down_difference/"+super_type+"/"+type_name+"/"+input_chrom+".txt")
        for line in infile:
            line = line.strip("\n").split()
            chrom, snp_pos, effect = line[0], int(line[2]), float(line[8])
            try: genome_effects[chrom+"_"+str(snp_pos)] += effect
            except: genome_effects[chrom+"_"+str(snp_pos)] = effect
    return genome_effects


def expression_effect():
    gene_info = read_GRCh38()
    autism_genes = read_autism_genes()
    probands, siblings = [], []
    proband_props, sibling_props = {}, {}
    infile = open("./datasets/denovo_snp/denovo_mutation.txt","r")
    line = infile.readline()
    annotations = line.strip("/n").split()
    for line in infile:
        line = line.strip("\n").split()
        snp_chr, snp_pos = line[0], int(line[1])
        A1, A2, gene_name = line[2], line[3], line[7]
        proband, individual, score = line[4], line[5], float(line[6])
        snp_id = snp_chr + "_" + str(snp_pos)
        try: distance = int(line[8])
        except: continue
        if line[annotations.index("is_Constrained_PLIScoreOver0.9_Werling_et_al_dna")] == "FALSE": continue 
        if gene_name not in gene_info.keys(): continue
        if abs(snp_pos-gene_info[gene_name][1]) > 2000 or abs(snp_pos-gene_info[gene_name][1]) < 1000: continue  
        if proband == "TRUE": probands.append(score)
        else: siblings.append(score)
    print("probands: " + str(len(probands)) + "\tsiblings: " + str(len(siblings)))
    probands = sorted(probands, reverse=True)[:int(len(probands)*float(target_prop))]
    siblings = sorted(siblings, reverse=True)[:int(len(siblings)*float(target_prop))]
    statistic, pvalue = ranksums(probands, siblings, alternative='greater')
    print(str(np.median(probands)) + "\t" + str(np.median(siblings)) + "\t" + str(pvalue)) 
    return probands, siblings


def extract_genes(super_type, annotation_idx):
    enhancers = read_enhancers()
    gene_info, gene_promoters = read_GRCh38()
    mutations, individuals, Sequences = read_denovo()
    conserved_genes, genome_denovo, genome_cpg = {}, {}, {}
    taxonomy, cell_types, sub_types = read_taxonomy()
    type_names = sorted(cell_types[super_type])
    infile = open("./datasets/denovo_snp/denovo_snp.csv","r")
    line = infile.readline()
    annotations = line.strip("\n").split(",")
    for chrom_idx in range(1, 23):
        for type_name in type_names:
            if type_name not in genome_denovo.keys(): genome_denovo[type_name] = {}
            infile = open("./outputs/denovo_mQTL/"+mc_type+"_mQTL/merge_difference/"+super_type+"/"+type_name+"/chr"+str(chrom_idx)+".txt")
            for line in infile:
                line = line.strip("\n").split()
                chrom, snp_pos, effect = line[0], int(line[2]), float(line[8])
                genome_denovo[type_name][chrom+"_"+str(snp_pos)] = effect
    for type_name in type_names:
        probands, siblings, conserved_genes[type_name] = [], [], []
        for key in genome_denovo[type_name].keys():
            chrom, position = key.split("_")[0], int(key.split("_")[1])
            effect = genome_denovo[type_name][key]
            if key not in mutations.keys(): continue
            proband, Consequence, gene_name, distance = mutations[key][6], mutations[key][8], mutations[key][9], mutations[key][11]
            if float(mutations[key][annotation_idx]) == 0: continue
            if gene_name not in gene_info.keys(): continue
            if abs(position-gene_info[gene_name][1]) > 2000 or abs(position-gene_info[gene_name][1]) < 1000: continue
            if proband == "case": probands.append(effect)
            else: siblings.append(effect)
            conserved_genes[type_name].append(gene_name)
        print(str(len(genome_denovo[type_name])) + "\tprobands: " + str(len(probands)) + "\tsiblings: " + str(len(siblings)))
        statistic, pvalue = ranksums(probands, siblings, alternative='greater')
        print(type_name + "\t" + str(np.median(probands)) + "\t" + str(np.median(siblings)) + "\t" + str(pvalue))
    return conserved_genes


def test_effect(super_type, annotation_idx, pvalues): 
    ATACs = read_ATAC()
    expressions = type_expressions(super_type)
    autism_genes = read_autism_genes()
    enhancers = read_enhancers()
    promoters = read_promoters()
    exon_info, gene_exons = read_exon()
    gene_info, gene_promoters = read_GRCh38()
    variants, individuals, target_samples = read_denovo()
    mutations, coding_samples = read_SPARK()
    #mutations, coding_samples = read_SSC()
    genome_denovo, genome_cpg = {}, {}
    taxonomy, cell_types, sub_types = read_taxonomy()
    type_names = sorted(cell_types[super_type])
    infile = open("./datasets/denovo_snp/denovo_snp.csv","r")
    line = infile.readline()
    annotations = line.strip("\n").split(",")
    for chrom_idx in range(1, 23):
        for type_name in type_names:
            if type_name not in genome_denovo.keys(): genome_denovo[type_name] = {}
            
            infile = open("./outputs/SPARK_mQTL/"+mc_type+"_mQTL/merge_difference/"+super_type+"/"+type_name+"/chr"+str(chrom_idx)+".txt")#super_type
            for line in infile:
                line = line.strip("\n").split()
                chrom, snp_pos, A1, A2, effect = line[0], int(line[2]), line[4], line[6], float(line[8])
                key = chrom + "_" + str(snp_pos)
                if key not in mutations.keys(): continue
                sample, proband, gene_name, conservation = mutations[key][4], mutations[key][5], mutations[key][6], mutations[key][8]
                if conservation == 0: continue
                genome_denovo[type_name][key] = effect
            """
            infile = open("./outputs/denovo_mQTL/"+mc_type+"_mQTL/up_difference/"+super_type+"/"+type_name+"/chr"+str(chrom_idx)+".txt")#super_type
            for line in infile:
                line = line.strip("\n").split()
                chrom, snp_pos, A1, A2, effect = line[0], int(line[2]), line[4], line[6], float(line[8])
                key = chrom + "_" + str(snp_pos)
                if key not in variants.keys(): continue
                if float(variants[key][annotation_idx]) == 0: continue
                #if float(variants[key][annotations.index("Functional_EpiH3K27ac")]) == 0: continue
                genome_denovo[type_name][key] = effect
             """
    genome_probands, genome_siblings = {}, {}
    for type_name in type_names:
        print("The number of unique mutations is " + str(len(genome_denovo[type_name])))
        proband_samples, sibling_samples, total_probands, total_siblings = [], [], [], []
        probands, proband_genes, siblings, sibling_genes = [], {}, [], {} 
        for key in genome_denovo[type_name].keys():
            chrom, position = key.split("_")[0], int(key.split("_")[1])
            effect = genome_denovo[type_name][key]
            if key not in mutations.keys() and key not in variants.keys(): continue
            gene_names = []
            if key in variants.keys():
                family, proband, sample, gene_name = variants[key][5], variants[key][6], variants[key][7], [variants[key][9]]
                gene_names = gene_names + gene_name 
            if key in mutations.keys():
                sample, proband, gene_name, conservation = mutations[key][4], mutations[key][5], mutations[key][6], mutations[key][8]
                family = sample.split(".")[0]
                gene_names = gene_names + gene_name
            if proband == "case": total_probands.append(sample)
            else: total_siblings.append(sample)
             
            if chrom not in gene_promoters.keys(): continue
            output_genes = search_gene(position, gene_promoters[chrom])
            if len(output_genes) > 0:
                output_genes = sorted(output_genes, key=lambda item: item[1])
                for idx in range(0, len(output_genes)): gene_names.append(output_genes[idx][0])  
            promoter = False
            for gene_name in gene_names:
                if gene_name not in gene_info.keys(): continue
                start, stop = gene_info[gene_name][2], gene_info[gene_name][3]
                strand, biotype = gene_info[gene_name][5], gene_info[gene_name][6]
                if strand == "+": distance = gene_info[gene_name][1]-position
                else: distance = position-gene_info[gene_name][1]
                #if biotype != "protein_coding": continue #biotype != "lncRNA"
                #if (position < start or position > stop) and (abs(distance) > 100000): continue
                #if abs(distance) < 2000: continue
                if gene_name not in autism_genes: continue
                promoter = True
            if promoter == False: continue
            
            enhancer_results = search_enhancer(position, enhancers[chrom])
            if len(enhancer_results) == 0: continue
            if proband == "case": proband_samples.append(sample)
            else: sibling_samples.append(sample)
            if proband == "case": probands.append(effect)
            else: siblings.append(effect)
        proband_samples, sibling_samples = list(set(proband_samples)), list(set(sibling_samples))
        total_probands, total_siblings = list(set(total_probands)), list(set(total_siblings))
        obs = [[len(proband_samples), len(total_probands)-len(proband_samples)],\
                [len(sibling_samples), len(total_siblings)-len(sibling_samples)]]
        prob_pvalue = stats.fisher_exact(obs, alternative='greater')
        print(len(total_probands), len(proband_samples), len(total_siblings), len(sibling_samples), prob_pvalue) 
        print(str(len(genome_denovo[type_name])) + "\tprobands: " + str(len(probands)) + "\tsiblings: " + str(len(siblings)))
        statistic, pvalue = ranksums(probands, siblings, alternative='greater')
        print(type_name + "\t" + str(np.median(probands)) + "\t" + str(np.median(siblings)) + "\t" + str(pvalue))
        pvalues[type_name] = pvalue
    return pvalues, genome_probands, genome_siblings


def read_autism_genes():
    autism_genes = {}
    infile = open("./outputs/gene_network/Denovo_TF/autism_genes", "r")
    line = infile.readline()
    for line in infile:
        line = line.strip("\n").split("\t")
        gene_name, gene_score = line[1], line[6]
        if gene_score == '1' or gene_score == '2': autism_genes[gene_name] = float(gene_score)
        else: autism_genes[gene_name] = 3
    print("The number of autism genes is " + str(len(autism_genes)))
    return autism_genes


def filter_effect(super_type, annotation_idx, pvalues):
    autism_genes = read_autism_genes()
    enhancers = read_enhancers()
    gene_info, gene_promoters = read_GRCh38()
    variants, individuals, target_samples = read_denovo()
    #mutations, coding_samples = read_SSC()
    #target_samples = target_samples + coding_samples
    genome_denovo, up_denovo, down_denovo = {}, {}, {}
    taxonomy, cell_types, sub_types = read_taxonomy()
    type_names = sorted(cell_types[super_type])
    infile = open("./datasets/denovo_snp/denovo_snp.csv","r")
    line = infile.readline()
    annotations = line.strip("\n").split(",")
    for chrom_idx in range(1, 23):
        for type_name in type_names:
            if type_name not in genome_denovo.keys(): genome_denovo[type_name] = {}  
            infile = open("./outputs/denovo_mQTL/"+mc_type+"_mQTL/up_difference/"+super_type+"/"+type_name+"/chr"+str(chrom_idx)+".txt")#super_type
            for line in infile:
                line = line.strip("\n").split()
                chrom, snp_pos, effect = line[0], int(line[2]), float(line[8])
                key = chrom + "_" + str(snp_pos)
                if key not in variants.keys(): continue
                if float(variants[key][annotation_idx]) == 0: continue
                genome_denovo[type_name][chrom+"_"+str(snp_pos)] = effect 
    for type_name in type_names:
        probands, siblings = [], []
        for key in genome_denovo[type_name].keys():
            chrom, position = key.split("_")[0], int(key.split("_")[1])
            effect = genome_denovo[type_name][key]
            if key not in variants.keys(): continue
            gene_names = []
            if key in variants.keys():
                family, proband, sample, gene_name = variants[key][5], variants[key][6], variants[key][7], [variants[key][9]]
                gene_names = gene_names + gene_name
            """ 
            promoter = False
            for gene_name in gene_names:
                if gene_name not in gene_info.keys(): continue
                strand, biotype = gene_info[gene_name][5], gene_info[gene_name][6]
                if strand == "+": distance = gene_info[gene_name][1]-position
                else: distance = position-gene_info[gene_name][1]
                if distance > 10000 or distance < 250: continue
                #if gene_name not in autism_genes: continue
                promoter = True
            if promoter == False:
                enhancer_results = search_enhancer(position, enhancers[chrom])
                if len(enhancer_results) == 0: continue
            """
            enhancer_results = search_enhancer(position, enhancers[chrom])
            if len(enhancer_results) == 0: continue
            if proband != "case": continue
            if sample not in target_samples: probands.append(effect)
            else: siblings.append(effect)
        statistic, pvalue = ranksums(probands, siblings, alternative='greater')
        print(str(len(genome_denovo[type_name])) + "\tprobands:" + str(len(probands)) + "\tsiblings:" + str(len(siblings)))
        print(type_name, np.median(probands), np.median(siblings), pvalue)
        pvalues[type_name] = pvalue
    return pvalues, probands, siblings


def promoter_enhancer(super_type, annotation_idx, pvalues):
    annotation_names = ["Functional_MidFetalATAC","Functional_EncodeDNase","Functional_EncodeTFBS","Functional_EpiDNase","Functional_MidFetalH3K27ac","Functional_PsychEncodeH3K27acCBC",\
            "Functional_ChmE12","Functional_ChmE13","Functional_ChmE2","Functional_ChmE4","Functional_ChmE6","Functional_ChmE7","GENCODE_Silent"]
    autism_genes = read_autism_genes()
    enhancers = read_enhancers()
    gene_info = read_GRCh38()
    mutations, individuals = read_denovo()
    genome_denovo, up_denovo, down_denovo = {}, {}, {}
    taxonomy, cell_types, sub_types = read_taxonomy()
    type_names = sorted(cell_types[super_type])
    infile = open("./datasets/denovo_snp/denovo_snp.csv","r")
    line = infile.readline()
    annotations = line.strip("\n").split(",")
    for chrom_idx in range(1, 23):
        for type_name in type_names:
            if type_name not in up_denovo.keys(): up_denovo[type_name] = {}
            if type_name not in down_denovo.keys(): down_denovo[type_name] = {}
            if type_name not in genome_denovo.keys(): genome_denovo[type_name] = {}
            infile = open("./outputs/denovo_mQTL/"+mc_type+"_mQTL/up_difference/"+super_type+"/"+type_name+"/chr"+str(chrom_idx)+".txt")#super_type
            for line in infile:
                line = line.strip("\n").split()
                chrom, snp_pos, effect = line[0], int(line[2]), float(line[8])
                up_denovo[type_name][chrom+"_"+str(snp_pos)] = effect
            for key in up_denovo[type_name].keys():
                genome_denovo[type_name][key] = up_denovo[type_name][key]
    for type_name in type_names:
        print("The number of predicted SNPs is " + str(len(genome_denovo[type_name])))
    genome_probands, genome_siblings = {}, {}
    proband_promoter, sibling_promoter = 0, 0
    os.system("mkdir ./outputs/annotation_mQTL/Autism_mutation/"+mc_type+"_mQTL/"+super_type)
    for type_name in type_names:
        #output = open("./outputs/annotation_mQTL/Autism_mutation/"+mc_type+"_mQTL/"+super_type+"/"+type_name+".txt", "w")
        probands, siblings = [], []
        for key in genome_denovo[type_name].keys():
            chrom, position = key.split("_")[0], int(key.split("_")[1])
            effect = genome_denovo[type_name][key]
            if key not in mutations.keys(): continue
            proband, snp_type, gene_name, gene_id = mutations[key][6], mutations[key][8], mutations[key][9], mutations[key][10]
            #results = search_enhancer(position, enhancers[chrom])
            #if len(results) > 0: continue 
            if float(mutations[key][annotation_idx]) == 0: continue
            if gene_name not in autism_genes: continue
            if autism_genes[gene_name] > 1: continue
            if proband == "case": 
                probands.append(effect)
                if gene_name not in genome_probands.keys(): genome_probands[gene_name] = []
                genome_probands[gene_name].append(effect)
                phenotype = "Proband"
            else:
                siblings.append(effect)
                if gene_name not in genome_siblings.keys(): genome_siblings[gene_name] = []
                genome_siblings[gene_name].append(effect)
                phenotype = "Sibling"
            #output.write(chrom + "\t" + str(position) + "\t" + str(effect) + "\t" + phenotype + "\n")
        #output.close()
        print(str(len(genome_denovo[type_name])) + "\tprobands: " + str(len(probands)) + "\tsiblings: " + str(len(siblings)))
        statistic, pvalue = ranksums(probands, siblings, alternative='greater')
        print(type_name + "\t" + str(np.median(probands)) + "\t" + str(np.median(siblings)) + "\t" + str(pvalue))
        pvalues[type_name] = pvalue
    return pvalues, genome_probands, genome_siblings


def format_denovo():
    type_names = os.listdir("./outputs/plot/denovo_effect/Genome/Top_"+str(target_prop)+"/"+mc_type)
    type_names = [type_name.split(".")[0] for type_name in type_names]
    type_names = sorted(type_names)
    output = open("./outputs/plot/denovo_effect/Genome/Top_"+str(target_prop)+"/"+mc_type+".txt", "w")
    output.write("Chrom\tPosition\tCell_type\tPhenotype\tEffect\n")
    for type_idx,type_name in enumerate(type_names):
        if type_name == "": continue
        print("Reading\t" + str(type_idx) + "\t" + type_name)
        infile = open("./outputs/plot/denovo_effect/Genome/Top_"+str(target_prop)+"/"+mc_type+"/"+type_name+".txt", "r")
        line = infile.readline()
        for line in infile:
            line = line.strip("\n").split("\t")
            chrom, position, phenotype, effect = line[0], line[1], line[2], line[3]
            if "chr" not in chrom: continue
            output.write(chrom + "\t" + position + "\t" + type_name + "\t" + phenotype + "\t" + effect + "\n")
    output.close()


def compare_effects():
    enhancers = read_enhancers()
    common_effects, rare_effects, denovo_effects, common_variants = {}, {}, {}, {}
    taxonomy, cell_types, sub_types = read_taxonomy()
    rare_variants = read_rare()
    common_variants = read_common()
    type_names = sorted(cell_types[target_type])
    rare_frequences = [0.01, 0.001, 0.0001]
    common_frequences = [0.5, 0.4, 0.3, 0.2, 0.1, 0.05]
    for type_name in type_names:
        common_effects[type_name], rare_effects[type_name], denovo_effects[type_name] = {}, {}, []
        for freq in rare_frequences: rare_effects[type_name][freq] = []
        for freq in common_frequences: common_effects[type_name][freq] = []
        infile = open("./outputs/rare_mQTL/"+mc_type+"_mQTL/merge_difference/"+target_type+"/"+type_name+"/chr22.txt","r")
        for line in infile:
            line = line.strip("\n").split()
            chrom, position, effect = line[0], int(line[2]), float(line[-1])
            key = chrom + "_" + str(position)
            freq = rare_variants[key][-1]
            rare_effects[type_name][freq].append(effect)
         
        infile = open("./outputs/common_mQTL/"+mc_type+"_mQTL/merge_difference/"+target_type+"/"+type_name+"/chr22.txt","r")
        for line in infile:
            line = line.strip("\n").split()
            chrom, position, effect = line[0], int(line[2]), float(line[-1])
            key = chrom + "_" + str(position)
            if key not in common_variants.keys(): continue
            freq = common_variants[key][-1]
            common_effects[type_name][freq].append(effect)
        """
        infile = open("./outputs/SSC_mQTL/"+mc_type+"_mQTL/merge_difference/"+target_type+"/"+type_name+"/chr"+str(chrom_idx)+".txt","r")
        for line in infile:
            line = line.strip("\n").split()
            chrom, position, effect = line[0], int(line[2]), float(line[8])
            denovo_effects[type_name].append(effect)
        """
        for idx in range(0, len(common_frequences)-1):
            large, small = common_frequences[idx], common_frequences[idx+1]
            statistic, pvalue = ranksums(common_effects[type_name][small], common_effects[type_name][large], alternative='greater')
            print(type_name, str(small)+"_"+str(large), np.mean(common_effects[type_name][small]), np.mean(common_effects[type_name][large]), statistic, pvalue)
        statistic, pvalue = ranksums(rare_effects[type_name][0.01], common_effects[type_name][0.05], alternative='greater')
        print(type_name, "0.01-0.05", np.mean(rare_effects[type_name][0.01]), np.mean(common_effects[type_name][0.05]), statistic, pvalue)
        statistic, pvalue = ranksums(rare_effects[type_name][0.001], rare_effects[type_name][0.01], alternative='greater')
        print(type_name, "0.001-0.01", np.mean(rare_effects[type_name][0.001]), np.mean(rare_effects[type_name][0.01]), statistic, pvalue)
        statistic, pvalue = ranksums(rare_effects[type_name][0.0001], rare_effects[type_name][0.001], alternative='greater')
        print(type_name, "0.0001-0.001", np.mean(rare_effects[type_name][0.0001]), np.mean(rare_effects[type_name][0.001]), statistic, pvalue)
        #statistic, pvalue = ranksums(denovo_effects[type_name], rare_effects[type_name][0.0001], alternative='greater')
        #print(type_name, "denovo-rare", np.mean(denovo_effects[type_name]), np.mean(rare_effects[type_name][0.0001]), statistic, pvalue)
        print("\n")
    return common_effects, rare_effects, denovo_effects


if __name__ == "__main__":
    for chrom_idx in range(1,23): multask_CH_diff("chr"+str(chrom_idx))
    #compare_effects()
    #format_denovo()
    #expression_effect()
    #extract_CH_methyl()
    """ 
    pvalues = {}
    target_annotations = ["Functional_EpiDNase","Functional_EpiH3K27me3","Functional_EpiH3K4me3","Functional_EpiH3K27ac"]
    annotation = "Conservation_all" #"Conservation_all"
    type_names = os.listdir("./outputs/denovo_mQTL/CAG_mQTL/up_difference")
    type_names = sorted(type_names)
    #mutations, individuals, Sequences = read_denovo()
    infile = open("./datasets/denovo_snp/denovo_snp.csv","r")
    line = infile.readline()
    annotations = line.strip("\n").split(",")
    for super_type in type_names:#:type_names:
        if super_type in ["MulTask","plot","PKJ"]: continue
        annotation_idx = annotations.index(annotation)
        pvalues, genome_probands, genome_siblings = test_effect(super_type, annotation_idx, pvalues)
        #pvalues, genome_probands, genome_siblings = filter_effect(super_type, annotation_idx, pvalues)
    _, pvals_corrected, _, _ = multipletests(list(pvalues.values()), method='fdr_bh')
    print(pvals_corrected)
    """
