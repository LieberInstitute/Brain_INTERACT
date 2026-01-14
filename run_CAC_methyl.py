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
methyl_type = sys.argv[1]
target_type = sys.argv[2]
input_chrom = sys.argv[3]

hg38_len = {"chr1":248956422,"chr2":242193529,"chr3":198295559,"chr4":190214555,"chr5":181538259,"chr6":170805979,
           "chr7":159345973,"chr8":145138636,"chr9":138394717,"chr10":133797422,"chr11":135086622,"chr12":133275309,
           "chr13":114364328,"chr14":107043718,"chr15":101991189,"chr16":90338345,"chr17":83257441,"chr18":80373285,
           "chr19":58617616,"chr20":64444167,"chr21":46709983,"chr22":50818468}
hg19_len = {"chr1":249250621,"chr2":243199373,"chr3":198022430,"chr4":191154276,"chr5":180915260,"chr6":171115067,
           "chr7":159138663,"chr8":146364022,"chr9":141213431,"chr10":135534747,"chr11":135006516,"chr12":133851895,
           "chr13":115169878,"chr14":107349540,"chr15":102531392,"chr16":90354753,"chr17":81195210,"chr18":78077248,
           "chr19":59128983,"chr20":63025520,"chr21":48129895,"chr22":51304566}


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


def read_cell_meta():
    donor_names = ["H1930001", "H1930002", "H1930004"]
    taxonomy, cell_types, sub_types = read_taxonomy()
    cell_meta, type_data = {}, {}
    infile = open("./snm3Cseq/table-S5-cell-meta.csv", "r")
    line = infile.readline()
    for cell_idx,line in enumerate(infile):
        line = line.strip("\n").split(",")
        cell_name, donor, region_name, tech, type_idx = line[0], int(line[6]), line[7], line[8], line[9]
        if donor == 3: donor = 4
        donor = "H193000" + str(donor)
        #if donor != target_donor: continue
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


def read_CA_reads():
    directory_name = "/dcs05/lieber/hanlab/jzhou1/LONG_READS"
    directory = read_directory()
    cell_meta, type_data = read_cell_meta()
    methylation_data, feature_data = [], {}
    type_names = sorted(type_data.keys())
    for cell_idx,item in enumerate(type_data[target_type]):
        cell_name = item[0]
        if cell_name not in directory.keys(): continue
        cell_name, fold_name = directory[cell_name][0], directory[cell_name][1]
        if os.path.exists(directory_name+"/datasets/snmC-seq3_CA/"+fold_name+"/"+input_chrom+"/"+cell_name+".tsv") == False: continue
        infile = open(directory_name+"/datasets/snmC-seq3_CA/"+fold_name+"/"+input_chrom+"/"+cell_name+".tsv", "r")
        line = infile.readline()
        print(str(cell_idx) + "\t" + cell_name)
        for line in infile:
            line = line.strip("\n").split("\t")
            chrom,pos,strand,mc_class,mc_reads,total_reads = line[0],int(line[1]),line[2],line[3],int(line[4]),int(line[5])
            key = chrom+"_" + str(pos)
            if key not in feature_data.keys(): feature_data[key] = [chrom, pos, strand, mc_class, mc_reads, total_reads]
            else:
                feature_data[key][4] = feature_data[key][4] + mc_reads
                feature_data[key][5] = feature_data[key][5] + total_reads
    os.system("mkdir ./datasets/snmQTL/snmC-seq3_CA/Minor_types/" + target_type)
    output = open("./datasets/snmQTL/snmC-seq3_CA/Minor_types/"+ target_type + "/" + input_chrom + ".txt", "w")
    for cpg_key in sorted(list(feature_data.keys())):
        item_data = feature_data[cpg_key]
        mc_reads, total_reads = int(item_data[4]), int(item_data[5])
        target = round(mc_reads / total_reads, 5)
        chrom, pos, strand, mc_class = item_data[0], item_data[1], item_data[2], item_data[3]
        output.write(chrom+"\t"+str(pos)+"\t"+strand+"\t"+mc_class+"\t"+str(mc_reads)+"\t"+str(total_reads)+"\t1\n")
        item = {"chrom":chrom,"pos":pos,"strand":strand,"mc_class":mc_class,"total_reads":total_reads,"mc_reads":mc_reads,"target":target}
        methylation_data.append(item)
    print("The number of samples is " + str(len(methylation_data)))
    json.dump(methylation_data, open("./datasets/snmQTL/snmC-seq3_CA/Minor_types/"+target_type+"/"+input_chrom+".json","w"))


def read_develop_reads():
    target_region, target_donor = target_type.split("-")[0], target_type.split("-")[1]
    methylation_data, feature_data = {}, []
    directory_name = "/dcs05/lieber/hanlab/jzhou1/LONG_READS"
    infile = gzip.open(directory_name+"/datasets/develop_human/single_data/"+target_region+"_"+target_donor+"/allc_"+target_type+".tsv.gz","r")
    for idx,line in enumerate(infile):
        line = line.decode().strip("\n").split()
        chrom,pos,strand,content,mc_count,total_count = line[0], int(line[1]), line[2], line[3], int(line[4]), int(line[5])
        if content[:len(methyl_type)] != methyl_type: continue
        if methyl_type == "CG" and strand == "-": pos, strand = pos-1, "+"
        key = chrom + "_" + str(pos)
        if chrom not in methylation_data.keys(): methylation_data[chrom] = {}
        if len(methylation_data[chrom]) % 10000 == 0: print(chrom + "\t" + str(len(methylation_data[chrom])))
        if key not in methylation_data[chrom].keys(): methylation_data[chrom][key] = [chrom, pos, strand, content, mc_count, total_count]
        else:
            methylation_data[chrom][key][4] += mc_count
            methylation_data[chrom][key][5] += total_count
    for input_chrom in methylation_data.keys():
        feature_data = []
        for key in methylation_data[input_chrom].keys():
            chrom, position = key.split("_")[0], int(key.split("_")[1])
            item = methylation_data[input_chrom][key]
            strand, content, mc_reads, total_reads = item[2], item[3], item[4], item[5]
            #if total_reads < 30: continue
            target = round(mc_reads / total_reads, 5)
            item_data = {"type_name":target_type,"chrom":chrom,"pos":position,"strand":strand,"mc_reads":mc_reads,"total_reads":total_reads,"target": target}
            feature_data.append(item_data)
        print("The number of valid samples for " + input_chrom + " is " + str(len(feature_data)))
        os.system("mkdir ./datasets/develop_human/snmC-seq3_"+methyl_type+"/"+target_region+"_"+target_donor+"/"+target_type)
        json.dump(feature_data, open("./datasets/develop_human/snmC-seq3_"+methyl_type+"/"+target_region+"_"+target_donor+"/"+target_type+"/"+input_chrom+".json","w"))
    return methylation_data


def Refine_types():
    cell_types = {"VIP":"chr6:+:152750797:152759765","NDNF":"chr4:-:121035613:121073021","SST":"chr3:-:187668912:187670394",
        "PVALB":"chr22:-:36800684:36819479", "ALK":"chr2:-:29192774:29921586"}
    lines = target_type.split("-")
    target_region, target_donor = lines[0], lines[1]
    fold_name = target_region+"_"+target_donor
    mc_counts, total_counts = [], []
    for type_name in cell_types.keys():
        mc_counts, total_counts = [], []
        chrom, strand = cell_types[type_name].split(":")[0], cell_types[type_name].split(":")[1]
        start, stop = int(cell_types[type_name].split(":")[2]), int(cell_types[type_name].split(":")[3])
        #if strand == "-":
        #    adj_start = hg19_len[chrom] - stop
        #    adj_stop = hg19_len[chrom] - start
        #    start, stop = adj_start, adj_stop
        print("reading " + target_type)
        methylation_data = json.load(open("./datasets/develop_human/snmC-seq3_CAG/"+fold_name+"/"+target_type+"/"+chrom+".json","r"))
        for item in methylation_data:
            chrom, position, strand, mc_reads, total_reads = item["chrom"],item["pos"],item["strand"],item["mc_reads"],item["total_reads"]
            if position < start - 1000 or position > stop + 1000: continue
            mc_counts.append(mc_reads)
            total_counts.append(total_reads)
        methylation_data = json.load(open("./datasets/develop_human/snmC-seq3_CAC/"+fold_name+"/"+target_type+"/"+chrom+".json","r"))
        for item in methylation_data:
            chrom, position, strand, mc_reads, total_reads = item["chrom"],item["pos"],item["strand"],item["mc_reads"],item["total_reads"]
            if position < start - 1000 or position > stop + 1000: continue
            mc_counts.append(mc_reads)
            total_counts.append(total_reads)
        methylation_data = json.load(open("./datasets/develop_human/snmC-seq3_CAT/"+fold_name+"/"+target_type+"/"+chrom+".json","r"))
        for item in methylation_data:
            chrom, position, strand, mc_reads, total_reads = item["chrom"],item["pos"],item["strand"],item["mc_reads"],item["total_reads"]
            if position < start - 1000 or position > stop + 1000: continue
            mc_counts.append(mc_reads)
            total_counts.append(total_reads)
        print("the number of CG is " + str(len(total_counts)))
        mc_counts, total_counts = np.array(mc_counts,dtype=np.float32), np.array(total_counts,dtype=np.float32)
        methyl_value = np.sum(mc_counts) / np.sum(total_counts)
        print(type_name)
        #for idx in range(len(methyl_values)): print(methyl_values[idx])
        print("average = " + str(methyl_value))


def merge_develop_reads():
    valid_data, merge_data = {}, []
    for target_region in ["PFC"]:#HPC
        fold_name = target_region+"_"+target_donor
        #type_names = os.listdir("./datasets/develop_human/snmC-seq3_"+methyl_type+"/"+fold_name)
        type_names = ["PFC-infant-Exc-DL-ASTN1","PFC-infant-Exc-DL-GRIK4"]
        for type_name in type_names:
            if "-"+target_type not in type_name: continue
            lines = type_name.split("-")
            lines[0] = target_region
            type_name = "-".join(lines)
            if os.path.exists("./datasets/develop_human/snmC-seq3_"+methyl_type+"/"+fold_name+"/"+type_name+"/"+input_chrom+".json") == False: continue
            print("reading "  + target_region + " " + str(type_name))
            methylation_data = json.load(open("./datasets/develop_human/snmC-seq3_"+methyl_type+"/"+fold_name+"/"+type_name+"/"+input_chrom+".json","r"))
            for item in methylation_data:
                chrom, position, strand, mc_reads, total_reads = item["chrom"],item["pos"],item["strand"],item["mc_reads"],item["total_reads"]
                key = chrom+"_"+str(position)
                if key not in valid_data.keys(): valid_data[key] = item
                else:
                    valid_data[key]["mc_reads"] = valid_data[key]["mc_reads"] + mc_reads
                    valid_data[key]["total_reads"] = valid_data[key]["total_reads"] + total_reads
    for key in valid_data.keys():
        item = valid_data[key]
        chrom, position, strand, mc_reads, total_reads = item["chrom"],item["pos"],item["strand"],item["mc_reads"],item["total_reads"]
        if total_reads < 10: continue #20
        item["target"] = mc_reads / total_reads
        item["type_name"] = target_type
        merge_data.append(item)
    print("The total number of samples is " + str(len(methylation_data)))
    print("The number of valid samples is " + str(len(merge_data)))
    os.system("mkdir ./datasets/develop_human/snmC-seq3_"+methyl_type+"/Brain_"+target_donor+"/"+target_type)
    json.dump(merge_data, open("./datasets/develop_human/snmC-seq3_"+methyl_type+"/Brain_"+target_donor+"/"+target_type+"/"+input_chrom+".json","w"))
    return valid_data


def merge_type_reads():
    taxonomy, cell_types, sub_types = read_taxonomy()
    type_names = sorted(cell_types[target_type])
    methylation_data, feature_data, coverages, = [], {}, {}
    number_data = np.zeros(len(type_names), dtype=np.int)
    for type_idx,type_name in enumerate(type_names):
        coverages[type_name] = []
        if os.path.exists("./datasets/snmQTL/snmC-seq3_CA/Minor_types/"+type_name+"/"+input_chrom+".txt")==False: continue
        type_data = open("./datasets/snmQTL/snmC-seq3_CA/Minor_types/"+type_name+"/"+input_chrom+".txt", "r")
        for line in type_data:
            item = line.strip("\n").split()
            position, strand, mc_class, mc_reads, total_reads = int(item[1]), item[2], item[3], int(item[4]), int(item[5])
            if mc_class != "CAT": continue
            key = input_chrom + "_" + str(position) + "_" + strand
            if key not in feature_data.keys(): feature_data[key] = np.zeros((len(type_names), 2))
            feature_data[key][type_idx][0] += mc_reads
            feature_data[key][type_idx][1] += total_reads
            coverages[type_name].append(total_reads)
        print(str(type_idx) + "\t" + type_name + "\t" + str(np.mean(coverages[type_name])) + "\t" + str(len(feature_data)))
    threshold = np.zeros(len(type_names))
    for type_idx, type_name in enumerate(type_names):
        threshold[type_idx] = max(10, min(30,int(np.mean(coverages[type_name]))))
    for key in feature_data.keys():
        if len(methylation_data)%10000 == 0: print(len(methylation_data))
        chrom, position, strand = key.split("_")[0], int(key.split("_")[1]), key.split("_")[2]
        mc_reads, total_reads = feature_data[key][:,0], feature_data[key][:,1]
        target = np.divide(mc_reads, total_reads, out=np.zeros_like(mc_reads), where=total_reads!=0)
        target = np.round(target, decimals=4)
        target[total_reads < threshold] = -1
        if np.sum(target >= 0) < 1: continue
        number_data = number_data + (target >= 0)
        item_data = {"type_name":target_type, "chrom":chrom, "pos":position, "strand":strand, "target": target.tolist()}
        methylation_data.append(item_data)
    for type_idx,type_name in enumerate(type_names):
        print(str(type_idx) + "\t" + type_name + "\t" + str(number_data[type_idx]))
    print("The number of CpGs is " + str(len(methylation_data)))
    os.system("mkdir ./datasets/snmQTL/snmC-seq3_CAT/Cell_type/"+target_type)
    json.dump(methylation_data, open("./datasets/snmQTL/snmC-seq3_CAT/Cell_type/"+target_type+"/"+input_chrom+".json","w"))


def extract_CA_data():
    methylation_regions = {}
    methylation_data = []
    genome_data = json.load(open("./datasets/snmQTL/snmC-seq3_"+methyl_type+"/MulTask/Cell_type/"+target_type+"/"+input_chrom+".json","r"))
    for item in genome_data:
        chrom, position = item["chrom"], item["pos"]
        #strand = item["strand"]
        #if strand == "-": continue
        key = chrom+"_"+str(position//1000*1000)
        if key not in methylation_regions:
            methylation_data.append(item)
            methylation_regions[key] = 1
    print("The number of CpGs is " + str(len(methylation_data)))
    os.system("mkdir ./datasets/snmQTL/plus_"+methyl_type+"/"+target_type)
    json.dump(methylation_data, open("./datasets/snmQTL/plus_"+methyl_type+"/"+target_type+"/"+input_chrom+".json","w"))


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
            sequence = label_sequence(line,len(line))
            sequence = list(sequence)
            chromo.extend(sequence)
    for chrom in genome.keys():
        np.save("./datasets/hg38_genome/"+chrom, genome[chrom], allow_pickle=True) 
    return genome


def create_jobs():
    cell_meta, region_data = read_cell_meta()
    chroms = ["chr"+str(idx) for idx in range(1,23)]
    taxonomy, cell_types, sub_types = read_taxonomy()
    output = open("extract_data.txt","w")
    #for donor_name in ["H1930001","H1930002","H1930004"]:
    for mc_type in ["CG"]:
        for type_name in list(cell_types.keys()):
            #if type_name in ["ASC","EC","MGC","ODC","OPC","PC","VLCM"]: continue
            for chrom in chroms:
                command = "python run_CA_methyl.py " + mc_type + " " + type_name + " " + chrom+"\n"
                output.write(command)
    output.close()


if __name__ == "__main__":
    #merge_type_reads()
    #create_jobs()
    #read_GENOME()
    #read_cell_meta()
    #read_CA_reads()
    #read_develop_reads()
    #merge_develop_reads()
    #merge_type_reads()
    extract_CA_data()
