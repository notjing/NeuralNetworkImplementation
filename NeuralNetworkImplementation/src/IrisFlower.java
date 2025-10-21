import java.io.*;
import java.util.*;

public class IrisFlower {

	public static void main(String[] args)throws IOException{
		
		FileReader fr = new FileReader("datasets/iris.data.txt");
		BufferedReader br = new BufferedReader(fr);

		double[][] x = new double[120][4];
		double[][] y = new double[120][3];
		
		HashMap<String, Integer> flowerMap = new HashMap<String, Integer>();
		HashMap<Integer, String> revFlowerMap = new HashMap<Integer, String>();
		
		int idx = 0;
		int flowerIdx = 0;
		
		String s;
		while((s = br.readLine()) != null) {
			String[] input = s.split(",");
			
			for(int i = 0; i <= 3; i++) x[idx][i] = Double.parseDouble(input[i]);
			
			if(!flowerMap.containsKey(input[4])) {
				flowerMap.put(input[4], flowerIdx);
				revFlowerMap.put(flowerIdx, input[4]);
				flowerIdx++;
			}
			
			y[idx][flowerMap.get(input[4])] = 1;
			
			idx++;
		}
		
		fr = new FileReader("datasets/iris.test.txt");
		br = new BufferedReader(fr);
		
		double[][] x2 = new double[30][4];
		double[][] y2 = new double[30][3];
		
		idx = 0;
		while((s = br.readLine()) != null) {
			String[] input = s.split(",");
			
			for(int i = 0; i <= 3; i++) x2[idx][i] = Double.parseDouble(input[i]);
			
			y2[idx][flowerMap.get(input[4])] = 1;
			
			idx++;
		}
		
		Network model = new Network(new Layer[] {
				new Layer(32, 4, "dense", "relu"),
			    new Layer(8, 32, "dense", "relu"),
			    new Layer(3, 8, "dense", "linear")
		}, "Softmax", 0.001);
		
		double[] mean = new double[x[0].length];
		double[] stdDev = new double[x[0].length];
		
		for(int i = 0; i < mean.length; i++) {
			mean[i] = model.mean(model.transpose(x)[i]);
			stdDev[i] = model.stdDev(model.transpose(x)[i]);
		}
		
		model.normalizeData(x, mean, stdDev);
		model.normalizeData(x2, mean, stdDev);
		
		

		
		
		double avgAccuracy = 0.0;
		double[] accuracies = new double[10];
		
		for(int a = 0; a < 1; a++) {
			model.initialize();
			model.train(x, y, 4000, 0.00005);
			
			double correctRate = 0;
			for(int i = 0; i < x2.length; i++) {
				double[] prediction = model.predict(x2[i]);
				
				double mx = 0.0;
				int mxIdx = -1;
				int correct = -1;
				for(int j = 0; j < prediction.length; j++) {
					if(prediction[j] > mx) {
						mx = prediction[j];
						mxIdx = j;
					}
					
					if(y2[i][j] == 1) correct = j;
					
				}
				if(correct == mxIdx) correctRate++;

			}
			correctRate /= x2.length;
			avgAccuracy += correctRate;
			
			accuracies[a] = correctRate;
			
		}
		System.out.println(Arrays.toString(accuracies));
		System.out.println("Average Accuracy: " + avgAccuracy/10);

		
		
		
		
		
		
		
		
	}
	
}
