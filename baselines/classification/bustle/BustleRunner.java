/*
 * One binary BUSTLE run (Pigozzi, Medvet and Nenzi, "BUSTLE: a Versatile Tool for the Evolutionary
 * Learning of STL Specifications from Data", Evolutionary Computation 2024), for
 * baselines/classification/bustle.py. Launched with the JDK's source launcher, no build step:
 *
 *   java -cp <BUSTLE>/libs/JGEA.jar:<BUSTLE>/libs/moonlight.jar:<BUSTLE>/libs/jblas-1.2.4.jar:<BUSTLE>/target/STLRuleEvolutionaryInference.jar \
 *        BustleRunner.java train=<dir> test=<csv> grammar=<bnf> seed=<int> threads=<int> local=<bool> \
 *        generations=<int> time_limit_s=<double> out=<txt> log=<csv>
 *
 * The evolution is that of it.units.malelab.learningstl.Main with evolver=bustle and mod=supervised,
 * built from the same classes with the same settings (StandardWithEnforcedDiversityEvolver,
 * population 500, ramped half-and-half to depth 12, subtree mutation 0.2 / crossover 0.8,
 * tournament 5, worst replacement, 100 diversity attempts, 50 generations, the cached
 * SupervisedFitnessFunction with or without local search). Departures from Main:
 *   - the fitness trains on every series of <train> (Main keeps 20% of them aside as its test);
 *   - the evolution also stops at the first generation boundary past time_limit_s (JGEA's
 *     ElapsedTime, checked between generations, as Iterations is);
 *   - the robustness at time 0 of the best formula on the series of <train> and <test>, in file
 *     order, is written to <out>, so that the classifier can be evaluated on a test set.
 * <train> is in BUSTLE's format (data.csv, labels.csv, times.csv), already min-max scaled by the
 * caller, so that BUSTLE's own min-max scaling of it is the identity; <test> has data.csv's format
 * and is scaled by the caller with the train bounds. Must run with the parent of <train> as the
 * working directory (BUSTLE resolves its paths against ".").
 */

import eu.quanticol.moonlight.signal.Signal;
import it.units.malelab.jgea.core.Individual;
import it.units.malelab.jgea.core.evolver.Evolver;
import it.units.malelab.jgea.core.evolver.StandardWithEnforcedDiversityEvolver;
import it.units.malelab.jgea.core.evolver.stopcondition.ElapsedTime;
import it.units.malelab.jgea.core.evolver.stopcondition.Iterations;
import it.units.malelab.jgea.core.listener.Event;
import it.units.malelab.jgea.core.listener.Listener;
import it.units.malelab.jgea.core.order.PartialComparator;
import it.units.malelab.jgea.core.selector.Tournament;
import it.units.malelab.jgea.core.selector.Worst;
import it.units.malelab.jgea.core.util.Args;
import it.units.malelab.jgea.core.util.Misc;
import it.units.malelab.jgea.representation.grammar.cfggp.GrammarBasedSubtreeMutation;
import it.units.malelab.jgea.representation.grammar.cfggp.GrammarRampedHalfAndHalf;
import it.units.malelab.jgea.representation.tree.SameRootSubtreeCrossover;
import it.units.malelab.jgea.representation.tree.Tree;
import it.units.malelab.jgea.core.operator.GeneticOperator;
import it.units.malelab.learningstl.BuildingBlocks.FitnessFunctions.SupervisedFitnessFunction;
import it.units.malelab.learningstl.BuildingBlocks.ProblemClass;
import it.units.malelab.learningstl.BuildingBlocks.STLFormulaMapper;
import it.units.malelab.learningstl.TreeNodes.AbstractTreeNode;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.PrintStream;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.*;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.function.Predicate;

public class BustleRunner {

    /** BUSTLE's supervised fitness trained on all the series of the folder. */
    static class FullTrainFitness extends SupervisedFitnessFunction {
        FullTrainFitness(String path, boolean localSearch, Random random) throws IOException {
            super(path, localSearch, random);   // splits 80/20 with random, as Main
            this.positiveTraining.addAll(this.positiveTest);
            this.positiveTest.clear();
            this.negativeTraining.addAll(this.negativeTest);
            this.negativeTest.clear();
        }
    }

    /** Series of a csv in data.csv's format (header of variable names, one flattened
     * time-major series per line), times 0, 1, ..., T - 1 as BUSTLE's parser, values unscaled. */
    static List<Signal<Map<String, Double>>> readSignals(String path) throws IOException {
        List<Signal<Map<String, Double>>> signals = new ArrayList<>();
        try (BufferedReader reader = Files.newBufferedReader(Paths.get(path))) {
            String[] header = reader.readLine().split(",");
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.isEmpty()) continue;
                String[] v = line.split(",");
                Signal<Map<String, Double>> s = new Signal<>();
                int k = 0;
                for (int i = 0; i < v.length; i += header.length) {
                    Map<String, Double> record = new HashMap<>();
                    for (int j = 0; j < header.length; ++j) {
                        record.put(header[j], Double.parseDouble(v[i + j]));
                    }
                    s.add(k++, record);
                }
                signals.add(s);
            }
        }
        return signals;
    }

    static String join(double[] x) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < x.length; ++i) {
            if (i > 0) sb.append(',');
            sb.append(x[i]);
        }
        return sb.toString();
    }

    static double[] robustness(SupervisedFitnessFunction f, AbstractTreeNode formula,
                               List<Signal<Map<String, Double>>> signals) {
        double[] rho = new double[signals.size()];
        for (int i = 0; i < rho.length; ++i) {
            rho[i] = f.monitorSignal(signals.get(i), formula, false);
        }
        return rho;
    }

    public static void main(String[] args) throws Exception {
        String train = Args.a(args, "train", null);
        String test = Args.a(args, "test", null);
        String grammar = Args.a(args, "grammar", null);
        int seed = Integer.parseInt(Args.a(args, "seed", null));
        int threads = Integer.parseInt(Args.a(args, "threads", "1"));
        boolean local = Boolean.parseBoolean(Args.a(args, "local", "true"));
        int generations = Integer.parseInt(Args.a(args, "generations", "50"));
        double timeLimit = Double.parseDouble(Args.a(args, "time_limit_s", "Infinity"));
        String outPath = Args.a(args, "out", null);
        String logPath = Args.a(args, "log", null);

        Random r = new Random(seed);
        SupervisedFitnessFunction f = new FullTrainFitness(train, local, r);
        final ProblemClass p = new ProblemClass(grammar, f, new STLFormulaMapper());
        Map<GeneticOperator<Tree<String>>, Double> operators = new LinkedHashMap<>();
        operators.put(new GrammarBasedSubtreeMutation<>(12, p.getGrammar()), 0.2d);
        operators.put(new SameRootSubtreeCrossover<>(12), 0.8d);
        Evolver<Tree<String>, AbstractTreeNode, Double> evolver = new StandardWithEnforcedDiversityEvolver<>(
                p.getSolutionMapper(),
                new GrammarRampedHalfAndHalf<>(0, 12, p.getGrammar()),
                PartialComparator.from(Double.class).comparing(Individual::getFitness),
                500,
                operators,
                new Tournament(5),
                new Worst(),
                500,
                true,
                100
        );
        Predicate<Event<?, ?, ?>> stop = new Iterations(generations);
        if (Double.isFinite(timeLimit)) {
            stop = stop.or(new ElapsedTime(timeLimit * 1000.0, TimeUnit.MILLISECONDS));
        }
        final int[] lastIteration = {0};
        final long[] lastElapsed = {0};
        final double[] lastFitness = {Double.NaN};
        try (PrintStream log = new PrintStream(logPath)) {
            log.println("iteration;elapsed_ms;births;fitness_evaluations;best_fitness;best_size;best");
            Listener<Tree<String>, AbstractTreeNode, Double> listener = event -> {
                Individual<? extends Tree<String>, ? extends AbstractTreeNode, ? extends Double> best =
                        event.getOrderedPopulation().firsts().iterator().next();
                lastIteration[0] = event.getState().getIterations();
                lastElapsed[0] = event.getState().getElapsedMillis();
                lastFitness[0] = best.getFitness();
                log.println(event.getState().getIterations() + ";" + event.getState().getElapsedMillis() + ";"
                        + event.getState().getBirths() + ";" + event.getState().getFitnessEvaluations() + ";"
                        + best.getFitness() + ";" + best.getSolution().size() + ";" + best.getSolution());
                log.flush();
            };
            ExecutorService executor = Executors.newFixedThreadPool(threads);
            Collection<AbstractTreeNode> solutions;
            try {
                solutions = evolver.solve(Misc.cached(p.getFitnessFunction(), 10), stop, r, executor, listener);
            } finally {
                executor.shutdown();
            }
            // the final population is the last event's, so lastFitness is the best's fitness (-G);
            // not f.apply(best), which with local search would re-optimize its parameters
            AbstractTreeNode best = solutions.iterator().next();   // as Main.saveData
            double[] rhoTrain = robustness(f, best, readSignals(train + "/data.csv"));
            double[] rhoTest = robustness(f, best, readSignals(test));
            try (PrintStream out = new PrintStream(outPath)) {
                out.println("formula\t" + best);
                out.println("size\t" + best.size());
                out.println("generations\t" + lastIteration[0]);
                out.println("elapsed_ms\t" + lastElapsed[0]);
                out.println("fitness\t" + lastFitness[0]);
                out.println("train_rho\t" + join(rhoTrain));
                out.println("test_rho\t" + join(rhoTest));
            }
        }
        System.exit(0);   // jblas and the cache may leave non-daemon threads
    }
}
