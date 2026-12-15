#! /usr/bin/perl

die "GeneTrack_GFF_File\tFragment_Size(bp)\tOutput_File\n" unless $#ARGV == 2;
my($input, $SIZE, $output) = @ARGV;
open(IN, "<$input") or die "Can't open $input for reading!\n";
open(OUT, ">$output") or die "Can't open $output for writing!\n";

# chr1    genetrack       .       10088   10168   21      +       .       stddev=18.4733674819
# chr1    genetrack       .       10280   10360   3       +       .       stddev=18.3726850394
# chr1    genetrack       .       10476   10556   3       +       .       stddev=12.3917535303
# chr1    genetrack       .       10869   10949   1       +       .       stddev=0.0

# Output
# chr7	cwpair	.	483584	483585	215.0	.	.	cw_distance=37
# chr7	cwpair	.	289508	289509	182.0	.	.	cw_distance=31
# chr7	cwpair	.	483554	483555	101.0	.	.	cw_distance=134
# chr7	cwpair	.	483538	483539	92.0	.	.	cw_distance=74

while($line = <IN>) {
        chomp($line);
        @array = split(/\t/, $line);
	$array[8] = "cw_distance=$SIZE";
	print OUT join("\t", @array),"\n";
}
close IN;
close OUT;
