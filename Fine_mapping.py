import sys
import random
import gzip
import numpy as np
import scipy.stats as stats
import math
import os
from scipy.spatial import distance
from scipy.stats import ranksums
#from statsmodels.stats.multitest import multipletests

mc_type = sys.argv[1]
target_type = sys.argv[2]
target_chrom = sys.argv[3]

whole_chroms = ["chr1","chr2","chr3","chr4","chr5","chr6","chr7","chr8","chr9","chr10","chr11","chr12","chr13","chr14","chr15","chr16","chr17","chr18","chr19","chr20","chr21","chr22"]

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


def get_pos():
    genome = np.load("./datasets/backup/genome.npy",allow_pickle=True).item()
    infile = open("./datasets/1KGCEU_qc.bim","r")
    pos2id = {}
    for idx,line in enumerate(infile):
        line = line.strip("\n").split("\t")
        snp_chr,snp_pos,snp_id = "chr"+line[0],int(line[3]),line[1]
        A1,A2 = line[4],line[5]
        if genome[snp_chr][snp_pos-1] == A1:
            REF,ALT = A1,A2
        else:
            REF,ALT = A2,A1
        pos2id[snp_chr+"_"+str(snp_pos)] = [snp_id, REF, ALT]
    return pos2id


def read_rare():
    SNPs = []
    genome = np.load("./datasets/backup/hg38_genome.npy",allow_pickle=True).item()
    infile = open("./datasets/rare_snp/chr22.txt","r")
    start,end = 0, chr_len["chr22"]
    for line in infile:
        line = line.strip("\n").split("\t")
        snp_chr, snp_pos, snp_id = line[0], int(line[1]), line[2]
        A1, A2, freq = line[3], line[4], float(line[5])
        if genome[snp_chr][snp_pos-1] == A1: REF, ALT = A1, A2
        else: REF, ALT = A2, A1
        SNPs[snp_chr+"_"+str(snp_pos)] = [snp_id, REF, ALT, freq]
    return SNPs


def read_autism():
    genome = np.load("./datasets/backup/hg38_genome.npy",allow_pickle=True).item()
    SNPs, samples, variants, num_common = {}, [], {}, 0
    infile = open("./datasets/autism_snp/autism_snp.csv","r")
    line = infile.readline()
    for line in infile:
        line = line.strip("\n").split(",")
        variant = line[3][1:-1].split("_")
        snp_chr, snp_pos = variant[0], int(variant[1])
        A1, A2 = variant[2], variant[3]
        sample, snp_type, proband, CADD = line[4][1:-1], line[6][1:-1], line[9][1:-1], float(line[8])
        gene_name = line[5][1:-1].split(";")
        if len(A1) > 1 or len(A2) > 1: continue
        if genome[snp_chr][snp_pos-1] == A1: REF, ALT = A1, A2
        else: REF, ALT = A2, A1 
        snp_id = snp_chr + "_" + str(snp_pos)
        SNPs[snp_chr+"_"+str(snp_pos)] = [snp_id, REF, ALT]
    print("the number of SNP is %d" % len(SNPs))
    return SNPs


def read_SNP():
    infile = open("./data/snp_map.txt","r")
    SNP = {}
    line = infile.readline()
    for line in infile:
        line = line.strip("\n").split("\t")
        snp_chr,snp_pos,snp_id = "chr"+line[0],int(line[2]),line[1]
        A1,A2 = line[3],line[4]
        element = [snp_chr,snp_pos,snp_id,A1,A2]
        SNP[snp_id] = element
    return SNP


def max_pos_diff():
    #genome = np.load("./datasets/backup/genome.npy",allow_pickle=True).item()
    ref_mqtl,var_mqtl, chrom = {}, {}, target_chrom
    pos2id = get_pos()
    print("reading reference " + chrom)
    ref_data = np.load("./outputs/revised_genome/"+cell_type+"/reference/"+chrom+"/"+chrom+".npy",allow_pickle=True).item()
    print("reading variation " + chrom)
    var_data = np.load("./outputs/revised_genome/"+cell_type+"/variation/"+chrom+"/"+chrom+".npy",allow_pickle=True).item()
    
    map_mqtl = {}
    for pos in ref_data.keys():
        if pos not in var_data.keys(): continue
        ref_level, var_level = ref_data[pos], var_data[pos]
        diff, ab_diff = var_level-ref_level, np.abs(var_level-ref_level)
        cpg_pos, snp_pos = pos.split("_")[0], pos.split("_")[1]
        if chrom+"_"+snp_pos not in pos2id.keys(): continue
        var_id, REF, ALT = pos2id[chrom+"_"+str(snp_pos)]
        cpg_id = chrom+"_"+cpg_pos
        dis = abs(int(cpg_pos) - int(snp_pos))
        item = [chrom,var_id,snp_pos,REF,ALT,cpg_id,cpg_pos,ref_level,var_level,diff,ab_diff]
        try:
            if map_mqtl[var_id][10] < ab_diff: map_mqtl[var_id] = item
        except: map_mqtl[var_id] = item

    mqtl = map_mqtl.values()
    mqtl = sorted(mqtl,key=lambda element: element[10],reverse=True)
    outfile = open("./outputs/revised_genome/"+cell_type+"/difference/"+chrom+".txt","w")
    for k in range(0,len(mqtl)):
        element = mqtl[k]
        outline = element[0]+"\t"+str(element[6])+"\t"+str(element[2])+"\t"+str(element[3])+"\t"+str(element[7])+"\t"+\
        str(element[4])+"\t"+str(element[8])+"\t"+str(element[10])+"\n"
        outfile.write(outline)
    outfile.close()


def multask_CG_direction():
    genome = np.load("./datasets/backup/genome.npy",allow_pickle=True).item()
    pos2id = get_pos()
    taxonomy, cell_types, sub_types = read_taxonomy()
    type_names = sorted(cell_types[target_type])
    print("reading plus reference " + target_chrom)
    plus_ref_data = np.load("./outputs/mQTL/CG_mQTL/"+target_type+"/reference/"+target_chrom+"/"+target_chrom+".npy",allow_pickle=True).item()
    print("reading plus variation " + target_chrom)
    plus_var_data = np.load("./outputs/mQTL/CG_mQTL/"+target_type+"/variation/"+target_chrom+"/"+target_chrom+".npy",allow_pickle=True).item()
    os.system("mkdir ./outputs/mQTL/CG_mQTL/direction/"+target_type)
    for type_idx, type_name in enumerate(type_names):
        map_mqtl, mqtl = {}, []
        print(str(type_idx) + "\t" + type_name)
        for ref_pos in plus_ref_data.keys():
            pos = ref_pos.split("_")[0] + "_" + ref_pos.split("_")[1]
            if pos not in plus_var_data.keys():
                 pos = ref_pos.split("_")[0] + "_" + ref_pos.split("_")[1] + "_" + ref_pos.split("_")[2]
            if pos not in plus_var_data.keys(): continue
            if len(type_names) > 1:
                ref_level, var_level = plus_ref_data[ref_pos][type_idx], plus_var_data[pos][type_idx]
            else: ref_level, var_level = plus_ref_data[ref_pos], plus_var_data[pos]
            if len(map_mqtl) % 10000 == 0: print(len(map_mqtl))
            cpg_pos, snp_pos = pos.split("_")[0], pos.split("_")[1]
            if target_chrom+"_"+snp_pos not in pos2id.keys(): continue
            var_id, REF, ALT = pos2id[target_chrom+"_"+str(snp_pos)]
            cpg_id = target_chrom+"_"+cpg_pos
            diff = var_level-ref_level
            ab_diff = (var_level-ref_level)/math.log(1+ref_level+var_level)
            item = [target_chrom, var_id, snp_pos, REF, ALT, [[cpg_pos, round(ab_diff, 5)]]]
            try:
                map_mqtl[var_id][5].append([cpg_pos, round(ab_diff, 5)])
            except: map_mqtl[var_id] = item
        print("the number of snps is " + str(len(map_mqtl)))
        os.system("mkdir ./outputs/mQTL/CG_mQTL/direction/"+target_type+"/"+type_name)
        output = open("./outputs/mQTL/CG_mQTL/direction/"+target_type+"/"+type_name+"/"+target_chrom+".txt","w")
        for item in map_mqtl.values():
            line = str(item[5][0][0])+":"+str(item[5][0][1])
            for idx in range(1, len(item[5])):
                line = line + "," + str(item[5][idx][0])+":"+str(item[5][idx][1])
            outline = item[0] + "\t" + item[2] + "\t" + item[3] + "\t" + item[4] + "\t" + line
            output.write(outline + "\n")
        output.close()
    return plus_ref_data, plus_var_data


def multask_CG_diff(target_chrom):
    genome = np.load("./datasets/backup/genome.npy",allow_pickle=True).item()
    #pos2id = get_pos()
    #pos2id = read_rare()
    pos2id = read_autism()
    taxonomy, cell_types, sub_types = read_taxonomy()
    type_names = sorted(cell_types[target_type])
    print("reading plus reference " + target_chrom)
    plus_ref_data = np.load("./outputs/autism_mQTL/CG_mQTL/"+target_type+"/reference/"+target_chrom+"/"+target_chrom+".npy",allow_pickle=True).item()
    print("reading plus variation " + target_chrom)
    plus_var_data = np.load("./outputs/autism_mQTL/CG_mQTL/"+target_type+"/variation/"+target_chrom+"/"+target_chrom+".npy",allow_pickle=True).item()
    os.system("mkdir ./outputs/autism_mQTL/CG_mQTL/down_difference/"+target_type)
    os.system("mkdir ./outputs/autism_mQTL/CG_mQTL/up_difference/"+target_type)
    os.system("mkdir ./outputs/autism_mQTL/CG_mQTL/merge_difference/"+target_type)
    for type_idx, type_name in enumerate(type_names):
        map_mqtl, mqtl = {}, []
        print(str(type_idx) + "\t" + type_name)
        for ref_pos in plus_ref_data.keys():
            pos = ref_pos.split("_")[0] + "_" + ref_pos.split("_")[1] + "_" + ref_pos.split("_")[2]
            if pos not in plus_var_data.keys(): continue
            if len(type_names) > 1:
                ref_level, var_level = plus_ref_data[ref_pos][type_idx], plus_var_data[pos][type_idx]
            else: ref_level, var_level = plus_ref_data[ref_pos], plus_var_data[pos]
            if len(map_mqtl) % 10000 == 0: print(len(map_mqtl))
            cpg_pos, snp_pos = pos.split("_")[0], pos.split("_")[1]
            if target_chrom+"_"+snp_pos not in pos2id.keys(): continue
            var_id, REF, ALT = pos2id[target_chrom+"_"+str(snp_pos)]
            cpg_id = target_chrom+"_"+cpg_pos
            diff = var_level-ref_level
            ab_diff = (var_level-ref_level)/math.log(1+ref_level+var_level)
            item = [target_chrom, var_id, snp_pos, REF, ALT, cpg_id, cpg_pos, [[ref_level, var_level, ab_diff]]]
            try:
                map_mqtl[var_id][7].append([ref_level, var_level, ab_diff])
            except: map_mqtl[var_id] = item
        print("the number of snps is " + str(len(map_mqtl)))
        os.system("mkdir ./outputs/autism_mQTL/CG_mQTL/down_difference/"+target_type+"/"+type_name)
        down_output = open("./outputs/autism_mQTL/CG_mQTL/down_difference/"+target_type+"/"+type_name+"/"+target_chrom+".txt","w")
        os.system("mkdir ./outputs/autism_mQTL/CG_mQTL/up_difference/"+target_type+"/"+type_name)
        up_output = open("./outputs/autism_mQTL/CG_mQTL/up_difference/"+target_type+"/"+type_name+"/"+target_chrom+".txt","w")
        os.system("mkdir ./outputs/autism_mQTL/CG_mQTL/merge_difference/"+target_type+"/"+type_name)
        merge_output = open("./outputs/autism_mQTL/CG_mQTL/merge_difference/"+target_type+"/"+type_name+"/"+target_chrom+".txt","w")
        for item in map_mqtl.values():
            effects = np.array(item[7], dtype=np.float32)
            ref_level, var_level, effect = np.sum(effects[:,0]), np.sum(effects[:,1]), np.sum(effects[:,2])
            if len(effects[:,2][effects[:,2]>=0]) > 0: up_effect = np.sum(effects[:,2][effects[:,2]>=0])
            else: up_effect = 0
            if len(effects[:,2][effects[:,2]<=0]) > 0: down_effect = abs(np.sum(effects[:,2][effects[:,2]<=0]))
            else: down_effect = 0
            outline = item[0]+"\t"+item[6]+"\t"+item[2]+"\t"+item[3]+"\t"+str(ref_level)+"\t"+item[4]+"\t"+str(var_level)+"\t"+str(down_effect)
            down_output.write(outline + "\n")
            outline = item[0]+"\t"+item[6]+"\t"+item[2]+"\t"+item[3]+"\t"+str(ref_level)+"\t"+item[4]+"\t"+str(var_level)+"\t"+str(up_effect)
            up_output.write(outline + "\n")
            outline = item[0]+"\t"+item[6]+"\t"+item[2]+"\t"+item[3]+"\t"+str(ref_level)+"\t"+item[4]+"\t"+str(var_level)+"\t"+str(max(up_effect,down_effect))
            merge_output.write(outline + "\n")
        down_output.close()
        up_output.close()
        merge_output.close()
    return plus_ref_data, plus_var_data 


def search_region(position, regions):
    output_regions = []
    start, stop = 0, len(regions)
    while start < stop:
        middle = (start + stop) // 2
        if position > regions[middle][2]: start = middle + 1
        elif position < regions[middle][1]: stop = middle - 1
        else:
            for idx in range(start, stop):
                if position<regions[idx][2] and position>regions[idx][1]:
                    output_regions.append(regions[idx])
            break
    return output_regions


def read_snATAC(target_type):
    snATAC_data = {}
    fold_name = "/dcs05/lieber/hanlab/jzhou1/Methyl_GPT/datasets/snATAC/callpeak"
    infile = open(fold_name+"/H1930001/"+target_type+"/"+target_type+"_peaks.broadPeak","r")
    for line in infile:
        line = line.strip("\n").split("\t")
        chrom, start, stop = line[0], int(line[1]), int(line[2])
        if chrom not in whole_chroms: continue
        if chrom not in snATAC_data.keys(): snATAC_data[chrom] = []
        snATAC_data[chrom].append([chrom, start, stop])
    for chrom in snATAC_data.keys(): snATAC_data[chrom] = sorted(snATAC_data[chrom], key=lambda item: item[1])
    return snATAC_data


def multask_CH_diff():
    genome = np.load("./datasets/backup/genome.npy",allow_pickle=True).item()
    pos2id = get_pos()
    #pos2id = read_rare()
    taxonomy, cell_types, sub_types = read_taxonomy()
    type_names = sorted(cell_types[target_type])
    #type_names = [target_type]
    print("reading plus reference " + target_chrom)
    plus_ref_data = np.load("./outputs/mQTL/plus_"+mc_type+"_mQTL/"+target_type+"/reference/"+target_chrom+"/"+target_chrom+".npy",allow_pickle=True).item()
    print("reading plus variation " + target_chrom)
    plus_var_data = np.load("./outputs/mQTL/plus_"+mc_type+"_mQTL/"+target_type+"/variation/"+target_chrom+"/"+target_chrom+".npy",allow_pickle=True).item()
    os.system("mkdir ./outputs/mQTL/"+mc_type+"_mQTL/down_difference/"+target_type)
    os.system("mkdir ./outputs/mQTL/"+mc_type+"_mQTL/single_strand/"+target_type)
    os.system("mkdir ./outputs/mQTL/"+mc_type+"_mQTL/merge_difference/"+target_type)
    for type_idx, type_name in enumerate(type_names):
        map_mqtl, mqtl = {}, []
        print(str(type_idx) + "\t" + type_name)
        for ref_pos in plus_ref_data.keys():
            pos = ref_pos.split("_")[0] + "_" + ref_pos.split("_")[1]# + "_" + ref_pos.split("_")[2]
            if pos not in plus_var_data.keys(): 
                 pos = ref_pos.split("_")[0] + "_" + ref_pos.split("_")[1] + "_" + ref_pos.split("_")[2]
            if pos not in plus_var_data.keys(): continue
            if len(type_names) > 1:
                ref_level, var_level = plus_ref_data[ref_pos][type_idx], plus_var_data[pos][type_idx]
            else: ref_level, var_level = plus_ref_data[ref_pos], plus_var_data[pos]
            if len(map_mqtl) % 10000 == 0: print(len(map_mqtl))
            cpg_pos, snp_pos = pos.split("_")[0], pos.split("_")[1]
            if target_chrom+"_"+snp_pos not in pos2id.keys(): continue
            #if abs(int(cpg_pos) - int(snp_pos)) >= 999: continue 
            var_id, REF, ALT = pos2id[target_chrom+"_"+str(snp_pos)]
            cpg_id = target_chrom+"_"+cpg_pos
            diff = var_level-ref_level
            ab_diff = (var_level-ref_level)/ref_level
            #ab_diff = (var_level-ref_level)/math.log(1+ref_level+var_level)
            item = [target_chrom, var_id, snp_pos, REF, ALT, cpg_id, cpg_pos, [[ref_level, var_level, ab_diff]]]
            try: 
                map_mqtl[var_id][7].append([ref_level, var_level, ab_diff])
            except: map_mqtl[var_id] = item
        print("the number of snps is " + str(len(map_mqtl)))
        os.system("mkdir ./outputs/mQTL/"+mc_type+"_mQTL/down_difference/"+target_type+"/"+type_name)
        down_output = open("./outputs/mQTL/"+mc_type+"_mQTL/down_difference/"+target_type+"/"+type_name+"/"+target_chrom+".txt","w")
        os.system("mkdir ./outputs/mQTL/"+mc_type+"_mQTL/up_difference/"+target_type+"/"+type_name)
        up_output = open("./outputs/mQTL/"+mc_type+"_mQTL/up_difference/"+target_type+"/"+type_name+"/"+target_chrom+".txt","w")
        os.system("mkdir ./outputs/mQTL/"+mc_type+"_mQTL/merge_difference/"+target_type+"/"+type_name)
        merge_output = open("./outputs/mQTL/"+mc_type+"_mQTL/merge_difference/"+target_type+"/"+type_name+"/"+target_chrom+".txt","w")
        for item in map_mqtl.values():
            effects = np.array(item[7], dtype=np.float32)
            ref_level, var_level, effect = np.sum(effects[:,0]), np.sum(effects[:,1]), np.sum(effects[:,2])
            if len(effects[:,2][effects[:,2]>=0]) > 0: up_effect = np.sum(effects[:,2][effects[:,2]>=0])
            else: up_effect = 0
            if len(effects[:,2][effects[:,2]<=0]) > 0: down_effect = abs(np.sum(effects[:,2][effects[:,2]<=0]))
            else: down_effect = 0
            outline = item[0]+"\t"+item[6]+"\t"+item[2]+"\t"+item[3]+"\t"+str(ref_level)+"\t"+item[4]+"\t"+str(var_level)+"\t"+str(down_effect)
            down_output.write(outline + "\n")
            outline = item[0]+"\t"+item[6]+"\t"+item[2]+"\t"+item[3]+"\t"+str(ref_level)+"\t"+item[4]+"\t"+str(var_level)+"\t"+str(up_effect)
            up_output.write(outline + "\n")
            outline = item[0]+"\t"+item[6]+"\t"+item[2]+"\t"+item[3]+"\t"+str(ref_level)+"\t"+item[4]+"\t"+str(var_level)+"\t"+str(max(up_effect,down_effect))
            merge_output.write(outline + "\n")
        down_output.close()
        up_output.close()
        merge_output.close()
    return plus_ref_data, plus_var_data


def read_enhancers():
    enhancers = {}
    for type_name in ["Neuronal"]:#,"Oligo","Microglia","Astrocyte"]:
        infile = open("./datasets/enhancers/hg19/"+type_name+"_enhancers.txt","r")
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
    start, stop = 0, len(regions)
    while start < stop:
        middle = (start + stop) // 2
        if position > regions[middle][2]+2500: start = middle + 1
        elif position < regions[middle][1]-2500: stop = middle - 1
        else:
            for idx in range(start, stop):
                if position<regions[idx][2]+2500 and position>regions[idx][1]-2500:
                    output_regions.append(regions[idx])
            break
    return output_regions


def compare_effects():
    enhancers = read_enhancers()
    #target_chroms = ["chr1","chr2","chr5","chr6","chr9","chr10","chr13","chr14","chr17","chr18","chr22"]
    target_chroms = ["chr"+str(idx) for idx in range(1,23)]
    common_effects, rare_effects, denovo_effects = {}, {}, {}
    taxonomy, cell_types, sub_types = read_taxonomy()
    type_names = sorted(cell_types[target_type])
    for type_name in type_names:
        common_effects[type_name], rare_effects[type_name], denovo_effects[type_name] = [], [], []
        for chrom_name in target_chroms:
            infile = open("./outputs/mQTL/"+mc_type+"_mQTL/up_difference/"+target_type+"/"+type_name+"/"+chrom_name+".txt","r")
            for line in infile:
                line = line.strip("\n").split()
                chrom, position, effect = line[0], int(line[2]), float(line[-1])
                #results = search_enhancer(position, enhancers[chrom])
                #if len(results) == 0: continue
                common_effects[type_name].append(effect)
            """ 
            infile = open("./outputs/rare_mQTL/CAG_mQTL/up_difference/"+target_type+"/"+type_name+"/"+chrom_name+".txt","r")
            for line in infile:
                line = line.strip("\n").split()
                chrom, position, effect = line[0], int(line[2]), float(line[-1])
                #results = search_enhancer(position, enhancers[chrom])
                #if len(results) == 0: continue
                rare_effects[type_name].append(effect)
            """
            infile = open("./outputs/denovo_mQTL/"+mc_type+"_mQTL/single_strand/"+target_type+"/"+type_name+"/"+chrom_name+".txt","r")
            for line in infile:
                line = line.strip("\n").split()
                chrom, position, effect = line[0], int(line[2]), float(line[-2])
                #results = search_enhancer(position, enhancers[chrom])
                #if len(results) == 0: continue
                denovo_effects[type_name].append(effect)
        statistic, pvalue = ranksums(denovo_effects[type_name], common_effects[type_name], alternative='greater')
        print(type_name, np.mean(common_effects[type_name]), np.mean(denovo_effects[type_name]), statistic, pvalue)
    return common_effects, denovo_effects
     

if __name__ == "__main__":
    #for chrom_idx in range(1,23): multask_CH_diff("chr"+str(chrom_idx))
    #max_pos_diff()
    #multask_CG_direction()
    multask_CH_diff()
    #compare_effects()
