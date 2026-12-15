# repmatch.py
#
# Replicate matching script
# Matches paired peaks from two or more replicates
#
# By Pindi Albert, 2011
#
# Input: a directory of files, each a list of paired peaks from a replicate
# Format: Simple output from cwpair.py; chromosome, midpoint, midpoint+1, c-w sum, c-w distance
#
# Output: list of matched groups and list of unmatched orphans
# Files: key.txt (file to replicate IDsummary.txt, detail.txt, orphans.txt
# Format: see headers
#
# Run with no arguments or -h for usage and command line options
# Changes, August 13th, 2012.
# Changes made in the line 72-75, to accomodate for # tags in the file and in lines
# 358-359 to accomodate for keyerror in case the number of chromsomes are not same
# in both files.
# Changes, Dec 29, 2012
# It was found that in detail.txt file, the script was reporting other similar coordinate but different chromosome for a single binding site.
# For instance for position chr7 30 31, the reported binding site in other replicates were chr7 35 36, chr7 32 33 and chr9 33 34. chr9 position
# does not belong here. So changes where made to the lines,213-214, 220-222,228-230 and 371-374.



import csv, bisect, logging, sys, os, traceback
from optparse import OptionParser, IndentedHelpFormatter

logging.basicConfig(format='%(levelname)s:%(message)s', level=logging.INFO)

try:
    import matplotlib as mpl
    mpl.use('Agg')
    from matplotlib import pyplot
    graph_available = True
    
    # Graph settings
    Y_LABEL = 'Counts'
    X_LABEL = 'Number of matched replicates'
    TICK_WIDTH = 3
    ADJUST = [0.180, 0.9, 0.9, 0.1] # Amount to shift the graph to make labels fit, [left, right, top, bottom]
    pyplot.rc('xtick.major', size=10.00) # Length of tick marks, use TICK_WIDTH for width
    pyplot.rc('ytick.major', size=10.00)    
    pyplot.rc('lines', linewidth=4.00)
    pyplot.rc('axes', linewidth=3.00)
    pyplot.rc('font', family='Arial', size=32.0)
        
except ImportError:
    logging.error('Unable to import matplotlib. Graphs will be unavailable.\n')
    graph_available = False
    
def gff_row(cname, start, end, score, source, type='.', strand='.', phase='.', attrs={}):
    return (cname, source, type, start, end, score, strand, phase, gff_attrs(attrs))
    
def gff_attrs(d):
    if not d:
        return '.'
    return ';'.join('%s=%s' % item for item in d.items())
    
def parse_gff_attrs(s):
    d = {}
    if s == '.':
        return d
    for item in s.split(';'):
        key, val = item.split('=')
        d[key] = val
    return d

class Replicate(object):
    def __init__(self, id, fname):
        self.id = id
        self.fname = fname
        self.parse(csv.reader(open(fname, 'rt'), delimiter='\t'))
        
    def parse(self, reader):
        self.chromosomes = {}
        #reader.next()
        for line in reader:
            if line[0].startswith("#") or line[0].startswith('"'):
                continue
            if len(line) == 9: # gff
                cname, junk, junk, mid, midplus, value, strand, junk, attrs = line
                attrs = parse_gff_attrs(attrs)
                distance = attrs['cw_distance']
            else: # txt
                cname, mid, midplus, value, distance = line
            mid = int(mid)
            midplus = int(midplus)
            value = float(value)
            distance = int(distance)
            if cname not in self.chromosomes:
                self.chromosomes[cname] = Chromosome(cname)
            chrom = self.chromosomes[cname]
            chrom.add_peak(Peak(cname, mid, value, distance, self))
        for chrom in self.chromosomes.values():
            chrom.sort_by_index()
        logging.debug('Read file %s. %d peaks processed.' % (self.fname, self.size()))
        
    def filter(self, up_limit, low_limit):
        for chrom in self.chromosomes.values():
            chrom.filter(up_limit, low_limit)
        
    def size(self):
        return sum([len(c.peaks) for c in self.chromosomes.values()])
        
class Chromosome(object):
    def __init__(self, name):
        self.name = name
        self.peaks = []
    def add_peak(self, peak):
        self.peaks.append(peak)
    def sort_by_index(self):
        self.peaks.sort(key=lambda peak: peak.midpoint)
        self.keys = make_keys(self.peaks)
    def remove_peak(self, peak):
        i = bisect.bisect_left(self.keys, peak.midpoint)
        if i < len(self.peaks) and self.peaks[i].midpoint == peak.midpoint: # If the peak was actually found
            del self.keys[i]
            del self.peaks[i]
    def filter(self, up_limit, low_limit):
        self.peaks = [p for p in self.peaks if low_limit <= p.distance <= up_limit ]
        self.keys = make_keys(self.peaks)


class Peak(object):
    def __init__(self, chrom, midpoint, value, distance, replicate):
        self.chrom = chrom
        self.value = value
        self.midpoint = midpoint
        self.distance = distance
        self.replicate = replicate
        
    @property
    def normalized_value(self):
        return self.value * global_median / self.replicate.median
        
class PeakGroup(object):
    def __init__(self):
        self.peaks = {}
    def add_peak(self, repid, peak):
        self.peaks[repid] = peak
    @property
    def chrom(self):
        return self.peaks.values()[0].chrom
    @property
    def midpoint(self):
        return median([peak.midpoint for peak in self.peaks.values()])
    @property
    def num_replicates(self):
        return len(self.peaks)
    @property
    def median_distance(self):
        return median([peak.distance for peak in self.peaks.values()])
    @property
    def value_sum(self):
        return sum([peak.value for peak in self.peaks.values()])
    @property
    def normalized_value(self):
        return median([peak.normalized_value for peak in self.peaks.values()])
    @property
    def peakpeak_distance(self):
        keys = self.peaks.keys()
        return abs(self.peaks[keys[0]].midpoint - self.peaks[keys[1]].midpoint)
        
class FrequencyDistribution(object):
    def __init__(self, d=None):
        self.dist = d or {}

    def add(self, x):
        self.dist[x] = self.dist.get(x, 0) + 1
    def graph_series(self):
        x = []
        y = []
        for key, val in self.dist.items():
            x.append(key)
            y.append(val)
        return x, y
    def mode(self):
        return max(self.dist.items(), key=lambda data: data[1])[0]
    def size(self):
        return sum(self.dist.values())


def median(data):
    ''' Find the integer median of the data set '''
    if not data:
        return 0
    sdata = sorted(data)
    if len(data) % 2 == 0:
        return (sdata[len(data)//2] + sdata[len(data)//2-1] ) / 2
    else:
        return sdata[len(data)//2]

def make_keys(peaks):
    return [data.midpoint for data in peaks]

def get_window(chromosome, target_peaks, distance):
    ''' Returns a window of all peaks from a replicate within a certain distance of
    a peak from another replicate'''
    
    lower = target_peaks[0].midpoint
    upper = target_peaks[0].midpoint

    for peak in target_peaks:
        lower = min(lower, peak.midpoint - distance)
        upper = max(upper, peak.midpoint + distance)
        
    
    start_index = bisect.bisect_left(chromosome.keys, lower)
    end_index = bisect.bisect_right(chromosome.keys, upper)
    # Changed the line below by remove an error by Rohit Reja.
    #return chromosome.peaks[start_index:end_index]
    return (chromosome.peaks[start_index:end_index],chromosome.name)
    

def match_largest(window, peak,chrum):
    if not window:
        return None
    # Added this statement to remove the bug that allowed other chromosomes to be matched for a replicate by Rohit Reja.
    if peak.chrom != chrum:
        return None
    return max(window, key=lambda cpeak: cpeak.value)

def match_closest(window, peak,chrum):
    if not window:
        return None
    # Added this statement to remove the bug that allowed other chromosomes to be matched for a replicate by Rohit Reja.
    if peak.chrom != chrum:
        return None
    
    return min(window, key=lambda match: abs(match.midpoint - peak.midpoint))
    
PLOT_FORMATS = ['png', 'pdf', 'svg']
COLORS = 'krb'
    
def frequency_histogram(freqs, fname, labels=[], title=''):
    if not graph_available:
        logging.warning('Cannot output graph "%s"' % title)
        return
    pyplot.clf()
    pyplot.figure(figsize=(10, 10))
    for i, freq in enumerate(freqs):
        xvals, yvals = freq.graph_series()
        xvals.reverse() # Go from high to low
        pyplot.bar([x-0.4 + 0.8/len(freqs)*i for x in xvals], yvals, width=0.8/len(freqs), color=COLORS[i])
    pyplot.xticks( range(min(xvals), max(xvals)+1), 
        map(str,reversed(range(min(xvals), max(xvals)+1))))
    pyplot.xlabel(X_LABEL)
    pyplot.ylabel(Y_LABEL)
    pyplot.subplots_adjust(left=ADJUST[0], right=ADJUST[1], top=ADJUST[2], bottom=ADJUST[3])

    
    ax = pyplot.gca() 
    
    for l in ax.get_xticklines() + ax.get_yticklines():
        l.set_markeredgewidth(TICK_WIDTH)
    
    pyplot.savefig(fname)
    
    
    
METHODS = {'closest':match_closest, 'largest':match_largest}
    
def process_files(fnames, match_func, *args):
    if len(fnames) < 2:
        return
    if match_func == 'all':
        funcs = METHODS.keys()
    else:
        funcs = [match_func]
    statistics = [ perform_process(fnames, func, *args) for func in funcs]
    if match_func == 'all':
        frequency_histogram([stat['distribution'] for stat in statistics], os.path.join(statistics[0]['dir'], 'combined.%s' % statistics[0]['plot_format']), METHODS.keys())


def perform_process(fnames, match_func, distance, distance_step, num_required, up_limit, low_limit, plot_format, format):
    
    dir, name = os.path.split(fnames[0])

    
    replicates = []
    
    for i, fname in enumerate(fnames):
        if not os.path.basename(fname).startswith("S_"):
            continue
        try:
            r = Replicate(i+1, fname)
            replicates.append(r)
        except Exception:
            logging.error('Unable to parse file "%s". Use -v option for full traceback.' % (fname))
            logging.debug(traceback.format_exc())
            continue
        
    if len(replicates) < 2:
        logging.error('Could not parse enough replicates from directory "%s". Aborting.' % dir)
        return
    
    
    logging.info('Processing directory "%s" with match function "%s"' % (dir, match_func))
    
    attrs = 'd%sr%s' % (distance, num_required)
    if up_limit != 1000:
        attrs += 'u%d' % up_limit
    if low_limit != -1000:
        attrs += 'l%d' % low_limit
    if distance_step != 0:
        attrs += 's%d' % distance_step
    
    
    dir = os.path.join(dir, 'repmatch_output_%s_%s' % (match_func, attrs))
    if not os.path.exists(dir):
        os.mkdir(dir)
    

    
    def td_writer(name): # Returns a tab-delimited writer for a certain output
        return csv.writer(open(os.path.join(dir, name),'wt'), delimiter='\t')
    
    key_output = td_writer('key.txt')
    summary_output = td_writer('summary.%s' % format)
    detail_output = td_writer('detail.txt')
    orphan_output = td_writer('orphan.txt')
    
    key_output.writerow(('id', 'filename', 'median read count'))
    labels = ('chrom','median midpoint','median midpoint+1', 'median normalized reads', 'replicates', 'median c-w distance', 'reads sum')
    if format == 'txt':
        summary_output.writerow(labels)
    for replicate in replicates:
        labels += ('chrom', 'median midpoint', 'median midpoint+1', 'c-w sum', 'c-w distance', 'replicate id')
    detail_output.writerow(labels)
    orphan_output.writerow(('chrom', 'midpoint', 'midpoint+1', 'c-w sum', 'c-w distance', 'replicate id'))
    
    
    # Perform filtering
    if up_limit < 1000 or low_limit > -1000:
        before = sum([replicate.size() for replicate in replicates])
        for replicate in replicates:
            replicate.filter(up_limit, low_limit)
        after = sum([replicate.size() for replicate in replicates])
        logging.info('%d of %d peaks (%d%%) survived filtering.' % (after, before, after*100/before))
    
    # Actually merge the peaks
    
    peak_groups = []
    orphans = []
    
    mnum, mcount, onum = 0, 0, 0
    freq = FrequencyDistribution()

    def do_match(reps, distance):
        reps = reps[:] # Copy list because we will mutate it, but keep replicate references
        while len(reps) > 1:
            main = reps[0] # Iterate over each replicate as "main"
            reps.remove(main)
            for chromosome in main.chromosomes.values():
                peaks_by_value = chromosome.peaks[:]
                peaks_by_value.sort(key=lambda peak: -peak.value) # Sort main replicate by value
            
            
                def search_for_matches(group):
                    # Here we use multiple passes, expanding the window to be +- distance
                    # from *any* previously matched peak
                    while True:
                        new_match = False
                        for replicate in reps:
                            if replicate.id in group.peaks:
                                continue # Stop if match already found for this replicate
                            try:
                                # Lines changed to remove a major bug by Rohit Reja.
                                #window = get_window(replicate.chromosomes[chromosome.name], group.peaks.values(), distance)
                                #match = METHODS[match_func](window, peak)
                                window,chrum = get_window(replicate.chromosomes[chromosome.name], group.peaks.values(), distance)
                                match = METHODS[match_func](window, peak,chrum)
                                
                            except KeyError:
                                continue
                            if match:
                                group.add_peak(replicate.id, match)   
                                new_match = True
                        if not new_match:
                            break
            
                #Attempt to enlarge existing peak groups
                for group in peak_groups:
                    old_peaks = group.peaks.values()[:]
                    search_for_matches(group)
                    for peak in group.peaks.values():
                        if peak not in old_peaks:
                            peak.replicate.chromosomes[chromosome.name].remove_peak(peak)
            
                # Attempt to find new peaks groups
                for peak in peaks_by_value: # For each peak in the main replicate, search for matches in the other replicates
                    
                    matches = PeakGroup()
                    matches.add_peak(main.id, peak)
                    search_for_matches(matches)
                    if matches.num_replicates >= num_required: # Were enough replicates matched?
                        for peak in matches.peaks.values():
                            peak.replicate.chromosomes[chromosome.name].remove_peak(peak)
                        peak_groups.append(matches)
                        
    if distance_step <= 0: # Zero or less = no stepping
        do_match(replicates, distance)
    else:
        for d in range(0, distance, distance_step):
            do_match(replicates, d)
            
    for group in peak_groups:
        freq.add(group.num_replicates)
                        
            
    for replicate in replicates: # Collect together the remaining orphans
        for chromosome in replicate.chromosomes.values():
            for peak in chromosome.peaks:
                freq.add(1)
                orphans.append(peak)
            
            
    onum = freq.dist[1]
    #freq.dist[1] /= len(replicates) # Average the orphan count in the graph by # replicates
    mcount = sum([key*val for key, val in freq.dist.items() if key != 1])
    
            
    logging.info('Matched %d peaks. %d orphans.' % (mcount, onum))
    
    global_median_distance = median([group.peakpeak_distance for group in peak_groups ])
    logging.info('The median distance between matched peaks is %d.' % global_median_distance)
    global global_median
    global_median = median([peak.value for group in peak_groups for peak in group.peaks.values() ])
    logging.info('The global median read count is %.2f' % global_median)
    
    for replicate in replicates:
        #replicate.median = median([peak.value for chromosome in replicate.chromosomes.values() for peak in chromosome.peaks])
        replicate.median = median([peak.value for group in peak_groups for peak in group.peaks.values() if peak.replicate == replicate])
        logging.info('The median read count for replicate %d is %.2f' % (replicate.id, replicate.median))
        key_output.writerow((replicate.id, replicate.fname, replicate.median))
        
        
    for group in peak_groups:
        summary = (group.chrom, group.midpoint, group.midpoint+1,
                                 group.normalized_value, group.num_replicates, group.median_distance, group.value_sum)
        if format == 'txt':
            summary_output.writerow(summary)
        else: # gff
            summary_output.writerow(gff_row(cname=group.chrom, start=group.midpoint, end=group.midpoint+1,
                                            source='repmatch', score=group.normalized_value,
                                            attrs={'median_distance':group.median_distance,
                                                   'replicates':group.num_replicates,
                                                   'value_sum':group.value_sum}))
        for peak in group.peaks.values():
            summary += (peak.chrom, peak.midpoint, peak.midpoint+1, peak.value, peak.distance, peak.replicate.id)
        detail_output.writerow(summary)
    
    for orphan in orphans:
        orphan_output.writerow((orphan.chrom, orphan.midpoint, orphan.midpoint+1, orphan.value, orphan.distance, orphan.replicate.id))

    frequency_histogram([freq], os.path.join(dir, 'histogram.%s' % plot_format))
    
    return {'distribution':freq, 'dir':dir, 'plot_format':plot_format}

usage = '''
input_paths may be:
- a directory or list of directories to run on all files in them
- "." to run in the current directory

example usages:
python repmatch.py -d 100 -r 3 /path/to/a/data/directory 
python repmatch.py -m largest -d 25 .
'''.lstrip()


 
# We must override the help formatter to force it to obey our newlines in our custom description
class CustomHelpFormatter(IndentedHelpFormatter):
    def format_description(self, description):
        return description


def run():   
    parser = OptionParser(usage='%prog [options] input_paths', description=usage, formatter=CustomHelpFormatter())
    parser.add_option('-m', action='store', type='string', dest='method', default='closest',
                      help='Method of finding match. Valid options are closest (default), largest, and all (run with each method).')
    parser.add_option('-d', action='store', type='int', dest='distance', default=50,
                      help='Maximum distance between peaks in different replicates to allow merging. Default 50.')
    parser.add_option('-s', action='store', type='int', dest='step', default=0,
                      help='Step size of distance for each iteration. Default 0 (no stepping).')
    parser.add_option('-r', action='store', type='int', dest='replicates', default=2,
                      help='Minimum number of replicates that must be matched for merging to occur. Default 2.')
    parser.add_option('-l', action='store', type='int', dest='low_limit', default=-1000,
                      help='Lower limit for c-w distance filter. Default no filter.')
    parser.add_option('-u', action='store', type='int', dest='up_limit', default=1000,
                      help='Upper limit for c-w distance filter. Default no filter.')
    parser.add_option('-p', action='store', type='string', dest='plot_format', default='pdf',
                      help='Format to output graph in. Valid options are png, svg, and pdf (default).')
    parser.add_option('-o', action='store', type='string', dest='format', default='gff',
                      help='Format to output graph in. Valid options are gff (default) and txt.')
    parser.add_option('-v', action='store_true', dest='verbose', help='Verbose mode: displays debug messages')
    parser.add_option('-q', action='store_true', dest='quiet', help='Quiet mode: suppresses all non-error messages')
    (options, args) = parser.parse_args()
    
    if options.verbose:
        logging.getLogger().setLevel(logging.DEBUG) # Show all info/debug messages
    if options.quiet:
        logging.getLogger().setLevel(logging.ERROR) # Silence all non-error messages
        
    if options.method not in METHODS.keys() + ['all']:
        parser.error('%s is not a valid method. Use -h option for a list of valid methods.' % options.method)
    if options.plot_format not in PLOT_FORMATS:
        parser.error('%s is not a valid plot format. Use -h option for a list of valid formats.' % options.plot_format)
         
    if options.replicates < 2:
        parser.error('Number of replicates required must be at least 2.')
    
    if not args:
        parser.print_help()
        sys.exit(1)
        
    for path in args:
        if not os.path.exists(path):
            parser.error('Path %s does not exist.' % path)
        if not os.path.isdir(path):
            parser.error('Path %s is not a directory; this script can only run on entire directories.')
        dirs = [os.path.join(path, dname) for dname in os.listdir(path) if os.path.isdir(os.path.join(path, dname)) and 'output' not in dname]
        dirs.append(path)
        for dir in dirs:
            fnames = [os.path.join(dir, fname) for fname in os.listdir(dir) if not fname.startswith('.')]
            fnames = [fname for fname in fnames if os.path.isfile(fname)]
            process_files(fnames, options.method, options.distance, options.step, options.replicates, options.up_limit, options.low_limit, options.plot_format, options.format)

            

if __name__ == '__main__':
    run()
