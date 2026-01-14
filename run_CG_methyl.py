from collections import OrderedDict
from tokenization import Tokenizer
from scipy.stats import pearsonr, spearmanr
import numpy as np
import random
import gzip
import os
import sys
import json

#target_donor = sys.argv[1]
target_type = sys.argv[1]
input_chrom = sys.argv[2]

hg38_len = {"chr1":248956422,"chr2":242193529,"chr3":198295559,"chr4":190214555,"chr5":181538259,"chr6":170805979,
           "chr7":159345973,"chr8":145138636,"chr9":138394717,"chr10":133797422,"chr11":135086622,"chr12":133275309,
           "chr13":114364328,"chr14":107043718,"chr15":101991189,"chr16":90338345,"chr17":83257441,"chr18":80373285,
           "chr19":58617616,"chr20":64444167,"chr21":46709983,"chr22":50818468}
hg19_len = {"chr1":249250621,"chr2":243199373,"chr3":198022430,"chr4":191154276,"chr5":180915260,"chr6":171115067,
           "chr7":159138663,"chr8":146364022,"chr9":141213431,"chr10":135534747,"chr11":135006516,"chr12":133851895,
           "chr13":115169878,"chr14":107349540,"chr15":102531392,"chr16":90354753,"chr17":81195210,"chr18":78077248,
           "chr19":59128983,"chr20":63025520,"chr21":48129895,"chr22":51304566}


def read_taxonomy():
    taxonomy, cell_types  = {}, {}
    infile = open("./snm3Cseq/table-S4-cell-type-taxonomy.tsv", "r")
    line = infile.readline()
    for line in infile:
        line = line.strip("\n").split("\t")
        type_idx, sub_type, major_type, cell_class, infor = line[0], line[1], line[2], line[3], line[-1]
        if "/" in major_type: major_type = major_type.replace("/","")
        taxonomy[type_idx] = [sub_type, major_type, cell_class, infor]
        if major_type not in cell_types.keys(): cell_types[major_type] = []
        cell_types[major_type].append(sub_type)
    print("The number of cell_types is " + str(len(taxonomy)))
    return taxonomy, cell_types


def read_cell_meta():
    donor_names = ["H1930001", "H1930002", "H1930004"]
    taxonomy, cell_types = read_taxonomy()
    cell_meta, type_data = {}, {}
    infile = open("./snm3Cseq/table-S5-cell-meta.csv", "r")
    line = infile.readline()
    for cell_idx,line in enumerate(infile):
        line = line.strip("\n").split(",")
        cell_name, donor, region_name, tech, type_idx = line[0], int(line[6]), line[7], line[8], line[9]
        if donor == 3: donor = 4
        donor = "H193000" + str(donor)
        if donor != target_donor: continue
        if type_idx == "N/A": continue
        cell_meta[cell_name] = [cell_name, donor, region_name, tech, type_idx]
        type_name = taxonomy[type_idx][0]
        if type_name not in type_data.keys(): type_data[type_name] = []
        type_data[type_name].append([cell_name, donor, region_name, tech, type_idx])
    print("The number of cells is " + str(len(cell_meta)))
    print("The number of cell types is " + str(len(type_data)))
    for type_name in type_data.keys():
        print(type_name + "\t" + str(len(type_data[type_name])))
    return cell_meta, type_data


def read_directory():
    directory = {}
    directory_name = "/dcs05/lieber/hanlab/jzhou1/Bert_reQTL"
    fold_names = os.listdir(directory_name+"/datasets/snmC-seq3_CG")
    for idx,fold_name in enumerate(fold_names):
        print(str(idx) + "\t" + fold_name)
        cell_names = os.listdir(directory_name+"/datasets/snmC-seq3_CG/"+fold_name+"/"+input_chrom)
        for cell_name in cell_names:
            cell_name = cell_name.split(".")[0]
            lines = cell_name.split("_")
            short_name = "_".join(lines[1:])
            directory[short_name] = [cell_name, fold_name]
    print("The number of cells is " + str(len(directory)))
    return directory


def read_CpG_reads():
    directory_name = "/dcs05/lieber/hanlab/jzhou1/Bert_reQTL"
    directory = read_directory()
    cell_meta, type_data = read_cell_meta()
    methylation_data, feature_data = [], {}
    type_names = sorted(type_data.keys())
    for cell_idx,item in enumerate(type_data[target_type]):
        cell_name = item[0]
        if cell_name not in directory.keys(): continue
        print(str(cell_idx) + "\t" + cell_name)
        cell_name, fold_name = directory[cell_name][0], directory[cell_name][1]
        if os.path.exists(directory_name+"/datasets/snmC-seq3_CG/"+fold_name+"/"+input_chrom+"/"+cell_name+".tsv") == False: continue
        infile = open(directory_name+"/datasets/snmC-seq3_CG/"+fold_name+"/"+input_chrom+"/"+cell_name+".tsv", "r")
        line = infile.readline()
        for line in infile:
            line = line.strip("\n").split("\t")
            chrom,pos,strand,mc_class,mc_reads,total_reads = line[0],int(line[1]),line[2],line[3],int(line[4]),int(line[5])
            if strand == "-": strand, pos = "+", pos - 1
            key = chrom+"_" + str(pos)# + "_" + strand + "_" + mc_class
            if key not in feature_data.keys(): feature_data[key] = np.zeros(2,dtype=np.int32)
            feature_data[key][0] = feature_data[key][0] + mc_reads
            feature_data[key][1] = feature_data[key][1] + total_reads
    os.system("mkdir ./datasets/snmQTL/snmC-seq3_CG/" + target_donor + "/" + target_type)
    output = open("./datasets/snmQTL/snmC-seq3_CG/"+target_donor+"/"+target_type+"/"+input_chrom+".txt", "w")
    for cpg_key in sorted(list(feature_data.keys())):
        mc_reads, total_reads = int(feature_data[cpg_key][0]), int(feature_data[cpg_key][1])
        target = round(mc_reads / total_reads, 5)
        chrom, pos, strand, mc_class = cpg_key.split("_")[0], int(cpg_key.split("_")[1]), cpg_key.split("_")[2], cpg_key.split("_")[3]
        output.write(chrom+"\t"+str(pos)+"\t"+strand+"\t"+mc_class+"\t"+str(mc_reads)+"\t"+str(total_reads)+"\t1\n")
        item = {"chrom":chrom,"pos":pos,"strand":strand,"mc_class":mc_class,"total_reads":total_reads, "mc_reads":mc_reads, "target":target}
        methylation_data.append(item)
    output.close()
    print("The number of samples is " + str(len(methylation_data)))
    json.dump(methylation_data, open("./datasets/snmQTL/snmC-seq3_CG/"+target_donor+"/"+target_type+"/"+input_chrom+".json","w"))


def merge_type_reads():
    taxonomy, cell_types = read_taxonomy()
    type_names = sorted(cell_types.keys())
    methylation_data, feature_data, number_data = [], {}, np.zeros(len(type_names), dtype=np.int)
    type_names = os.listdir("/datasets/develop_human/snmC-seq3_CG/PFC_infant")
    for type_idx,type_name in enumerate(type_names):
        print(donor_name + "\t" + str(type_idx) + "\t" + type_name + "\t" + str(len(feature_data)))
        if os.path.exists("./datasets/snmQTL/snmC-seq3_CG/Major_types/"+donor_name+"/"+type_name+"/"+input_chrom+".json")==False: continue
        type_data = json.load(open("./datasets/snmQTL/snmC-seq3_CG/Major_types/"+donor_name+"/"+type_name+"/"+input_chrom+".json","r"))
        for item_data in type_data:
            position,mc_reads,total_reads,target = item_data["pos"],item_data["mc_reads"],item_data["total_reads"],item_data["target"]
            key = input_chrom + "_" + str(position)
            if key not in feature_data.keys(): feature_data[key] = np.zeros((len(type_names), 2))
            feature_data[key][type_idx][0] += mc_reads
            feature_data[key][type_idx][1] += total_reads
    medium_mask, small_mask = np.zeros(len(type_names)), np.zeros(len(type_names))
    for type_idx,type_name in enumerate(type_names):
        if type_name in ["L5-ET","THM-Exc","CA1","EC","VLMC","PC"]: medium_mask[type_idx] = 1
        elif type_name in ["CA3","THM-Inh","HIP-Misc1","PKJ"]: small_mask[type_idx] = 1
    for key in feature_data.keys():
        if len(methylation_data)%10000 == 0: print(len(methylation_data))
        chrom, position = key.split("_")[0], int(key.split("_")[1])
        mc_reads, total_reads = int(feature_data[key][:,0]), int(feature_data[key][:,1])
        target = np.divide(mc_reads, total_reads, out=np.zeros_like(mc_reads), where=total_reads!=0)
        target = np.round(target, decimals=4)
        target[(total_reads<50)*(medium_mask==0)*(small_mask==0)] = -1
        target[(total_reads<30)*(medium_mask==1)] = -1
        target[(total_reads<20)*(small_mask==1)] = -1
        if np.sum(target >= 0) < 10: continue
        number_data = number_data + (target >= 0)
        item_data = {"donor":target_donor, "chrom":chrom, "pos":position, "target": target.tolist()}
        methylation_data.append(item_data)
    for type_idx,type_name in enumerate(type_names):
        print(str(type_idx) + "\t" + type_name + "\t" + str(number_data[type_idx]))
    print("The number of CpGs is " + str(len(methylation_data)))
    json.dump(methylation_data, open("./datasets/snmQTL/snmC-seq3_CG/MulTask/"+target_donor+"/"+input_chrom+".json","w"))


def merge_CpG_reads():
    type_mapping = {}
    infile = open("./snm3Cseq/table-S4-cell-type-taxonomy.tsv", "r")
    line = infile.readline()
    for line in infile:
        line = line.strip("\n").split("\t")
        type_idx, sub_type, major_type, type_name = line[0], line[1], line[2], line[-1]
        if "/" in major_type: major_type = major_type.replace("/","")
        type_mapping[major_type] = type_name
    cell_types = {"Astrocyte":0,"Excneuron":1,"Inhneuron":2,"Microglia":3,"Oligo":4}
    directory_name = "/dcs05/lieber/hanlab/jzhou1/Bert_reQTL"
    cell_meta, type_data = read_cell_meta()
    methylation_data, number_data = [], np.zeros(len(cell_types), dtype=np.int)
    type_names = sorted(type_data.keys())
    for donor_name in ["H1930001","H1930002","H1930004"]:
        feature_data = {}
        for type_name in type_names:
            type_idx = cell_types[type_mapping[type_name]]
            type_data = json.load(open(directory_name+"/datasets/snmQTL/snmC-seq3_CG/"+target_donor+"/"+type_name+"/"+input_chrom+".json","r"))
            for item_data in type_data:
                chrom, position, total_reads, mc_reads = item_data["chrom"], item_data["pos"], item_data["total_reads"], item_data["mc_reads"]
                key = chrom + "_" + str(position)
                if key not in feature_data.keys(): feature_data[key] = np.zeros((len(cell_types), 2))
                feature_data[key][type_idx][0] += mc_reads
                feature_data[key][type_idx][1] += total_reads
                number_data[type_idx] += 1
            print(donor_name + "\t" + str(type_idx) + "\t" + type_name + "\t" + str(number_data[type_idx]))
        for key in feature_data.keys():
            chrom, position = key.split("_")[0], int(key.split("_")[1])
            target = np.ones(len(cell_types)) * -1
            mc_reads, total_reads = feature_data[key][:,0], feature_data[key][:,1]
            target[total_reads >= 50] = mc_reads[total_reads>=50] / total_reads[total_reads>=50]
            item_data = {"donor":donor_name, "chrom":chrom, "position":position, "target": target.tolist()}
            methylation_data.append(item_data)
    print("The number of CpGs is " + str(len(methylation_data)))
    json.dump(methylation_data, open("./datasets/snmQTL/snmC-seq3_CG/MulTask/Merge_data/"+input_chrom+".json","w"))


def label_sequence(sequence, MAX_SEQ_LEN):
    nucleotide_ind = {"N":0, "A":1, "T":2, "C":3, "G":4}
    X = np.zeros(MAX_SEQ_LEN)
    for i, ch in enumerate(sequence):
        X[i] = nucleotide_ind[ch]
    return X


def read_GENOME():
    nucleotide_ind = {"N":0, "A":1, "T":2, "C":3, "G":4}
    genome, size = {}, {}
    chromo, current_chr = list(), ""
    DNA_file = open("./datasets/hg38.fa")
    for line in DNA_file:
        line = line.strip("\t\r\n")
        if ">" in line:
            print(line)
            if current_chr == "":
                line = line.split()
                current_chr = "chr"+line[0][1:]
            else:
                genome[current_chr],size[current_chr] = chromo,len(chromo)
                print("the length of %s is %d " % (current_chr,size[current_chr]))
                chromo,line = list(),line.split()
                current_chr = "chr"+line[0][1:]
        else:
            #sequence = label_sequence(line,len(line))         
            sequence = line
            sequence = list(sequence)
            chromo.extend(sequence)
    #for chrom in genome.keys():
    #    np.save("./datasets/hg38_genome/"+chrom, genome[chrom], allow_pickle=True) 
    return genome


def shuffle_data():
    methylation_data, valid_data = [], []
    for chrom_idx in range(1,21):
        chrom = "chr" + str(chrom_idx)
        print("reading\t" + str(chrom))
        data_file = "./datasets/snmQTL/snmC-seq3_CT/MulTask/Reference/"+chrom+".json"
        chrom_data = json.load(open(data_file, "r"))
        if len(methylation_data) == 0: methylation_data = chrom_data
        else: methylation_data = methylation_data + chrom_data
        random.shuffle(methylation_data)
    for split_idx in range(0,20):
        number = len(methylation_data) // 20
        start, stop = split_idx * number, (split_idx+1) * number
        split_data = methylation_data[start: stop]
        json.dump(split_data, open("./datasets/snmQTL/snmC-seq3_CC/MulTask/Reference/Shuffle_data/split"+str(split_idx)+".json","w"))


def filter_data():
    genome = read_GENOME()
    methylation_data, valid_data = [], []
    print("reading\t" + str(input_chrom))
    data_file = "./datasets/snmQTL/snmC-seq3_CA/MulTask/Reference/Shuffle_data/"+input_chrom+".json"
    chrom_data = json.load(open(data_file, "r"))
    if len(methylation_data) == 0: methylation_data = chrom_data
    else: methylation_data = methylation_data + chrom_data
    for item_idx,item_data in enumerate(chrom_data):
        target = np.array(item_data["target"], dtype=np.float32)
        #if np.sum(target > 0.1) > 0:
        chrom, position = item_data["chrom"], item_data["pos"]
        mc_type = "".join(genome[chrom][position-1:position+1])
        print(mc_type)
        if mc_type == "CA":
            new_item = {"chrom":chrom,"pos":position,"strand":"+","target":item_data["target"]}
        else:
            new_item = {"chrom":chrom,"pos":position+1,"strand":"-","target":item_data["target"]}
        valid_data.append(new_item)
        print(str(item_idx) + "\t" + str(len(valid_data)) + "\t" + str(len(chrom_data)))
    json.dump(valid_data, open("./datasets/snmQTL/snmC-seq3_CA/MulTask/Reference/corrected_data/"+input_chrom+".json","w"))


def merge_develop_reads():
    type_names = os.listdir("./datasets/develop_human/snmC-seq3_CG/HPC_2T")
    methylation_data, feature_data = [], {}
    for type_idx,type_name in enumerate(type_names):
        if "Exc" not in type_name: continue
        print(str(type_idx) + "\t" + type_name + "\t" + str(len(feature_data)))
        if os.path.exists("./datasets/develop_human/snmC-seq3_CG/HPC_2T/"+type_name+"/"+input_chrom+".json")==False: continue
        type_data = json.load(open("./datasets/develop_human/snmC-seq3_CG/HPC_2T/"+type_name+"/"+input_chrom+".json","r"))
        for item_data in type_data:
            position,mc_reads,total_reads,target = item_data["pos"],item_data["mc_reads"],item_data["total_reads"],item_data["target"]
            key = input_chrom + "_" + str(position)
            if key not in feature_data.keys(): feature_data[key] = np.zeros(2)
            feature_data[key][0] += mc_reads
            feature_data[key][1] += total_reads
    for key in feature_data.keys():
        if len(methylation_data)%10000 == 0: print(len(methylation_data))
        chrom, position = key.split("_")[0], int(key.split("_")[1])
        mc_reads, total_reads = int(feature_data[key][0]), int(feature_data[key][1])
        target = mc_reads / total_reads
        target = round(target, 4)
        item_data = {"chrom":chrom, "pos":position, "total_reads":total_reads, "mc_reads":mc_reads, "target":target}
        methylation_data.append(item_data)
    print("The number of CpGs is " + str(len(methylation_data)))
    json.dump(methylation_data, open("./datasets/develop_human/snmC-seq3_CG/Brain_2T/Exc-HPC/"+input_chrom+".json","w"))


def read_phastCons():
    infile = open("./datasets/phastCons/hg38.phastCons100way.bed", "r")
    genome, complementary = {}, {}
    for chrom_idx in range(1,23):
        chrom_name = "chr"+str(chrom_idx)
        genome[chrom_name] = np.zeros(hg38_len[chrom_name])
        complementary[chrom_name] = np.zeros(hg38_len[chrom_name])
    for idx,line in enumerate(infile):
        if idx%1000000 == 0: print(idx)
        line = line.strip("\n").split()
        chrom, position, score = line[0], int(line[2]), float(line[3])
        if chrom not in genome.keys(): continue
        genome[chrom][position-1] = score
        complementary[chrom][hg38_len[chrom]-position+1-1] = score
    for chrom_idx in range(1,23):
        chrom_name = "chr"+str(chrom_idx)
        genome[chrom_name] = np.array(genome[chrom_name], dtype=np.float32)
        complementary[chrom_name] = np.array(complementary[chrom_name], dtype=np.float32)
        np.save("./datasets/phastCons/genome/"+chrom_name, genome[chrom_name], allow_pickle=True)
        np.save("./datasets/phastCons/complementary/"+chrom_name, complementary[chrom_name], allow_pickle=True)
        

if __name__ == "__main__":
    #create_jobs()
    #read_GENOME()
    #shuffle_data()
    #filter_data()
    #read_cell_meta()
    #read_CpG_reads()
    merge_CpG_reads()
    #merge_type_read()
    #merge_develop_reads()
    #read_phastCons()
