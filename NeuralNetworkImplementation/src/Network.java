
public class Network {
	
	Layer[] layers;
	String loss;
	double regularizationConstant;
	
	public Network(Layer[] layers, String loss){
		this.layers = layers;
		this.loss = loss;
		this.regularizationConstant = 0.0;
	}
	
	public Network(Layer[] layers, String loss, double regularizationConstant){
		this.layers = layers;
		this.loss = loss;
		this.regularizationConstant = regularizationConstant;
	}
	
	public void train(double[][] input, double[][] output, int epochs, double learningRate) {
		
		initialize();
		
		//System.out.println("Training...");
		
		for(int e = 0; e < epochs; e++) {
			double loss = 0.0;
			for(int i = 0; i < input.length; i++) {
				
				double[] x = input[i];
				for(int j = 0; j < layers.length; j++) {
					x = layers[j].forwardProp(x);
				}
				
				loss += calculateLoss(x, output[i]);
				
				Node[] nodes = layers[layers.length-1].nodes;
				
				double[] deltas  = new double[nodes.length];
				
				
				for(int j = 0; j < nodes.length; j++) {
					deltas[j] = nodes[j].backPropOutput(x[j] - output[i][j] ,learningRate, regularizationConstant);
				}
				
				for(int j = layers.length - 2; j >= 0; j--) {
				    double[] newDeltas = new double[layers[j].size];
				    for(int k = 0; k < layers[j].size; k++) {
				        newDeltas[k] = layers[j].nodes[k].backPropHidden(deltas, transpose(layers[j+1].getWeights())[k], learningRate, regularizationConstant);
				    }
				    deltas = newDeltas; 
				}
				
				
			}
			
			loss /= input.length;
			
			System.out.println("Epoch " + e + ":"  + " Loss: " + loss);
		}
		
		
		
	}
	
	
	
	public double[] predict(double[] input) {
		double[] x = input.clone();
	    
	    for(int i = 0; i < layers.length; i++) {
	        x = layers[i].forwardProp(x);
	    }
	    
	    if(loss.equals("Softmax")) {
	        return applySoftmax(x);
	    }
	    
	    return new double[1];
	    
	}
	
	public double[][] normalizeData(double[][] input, double[] mean, double[] stdDev) {
		
		double[][] tI = transpose(input);
		double[][] ret = new double[input[0].length][input.length];
		
		for(int i = 0; i < tI.length; i++) {
			double[] data = tI[i];
			for(int j = 0; j < tI[0].length; j++) {
				data[j] = (data[j] - mean[i])/stdDev[i];			
			}
			ret[i] = data;
		}
		
		return transpose(ret);
		
	}
	
	public double mean(double[] data) {
		double sum = 0.0;
		for(int i = 0; i < data.length; i++) sum += data[i];
		
		return sum / data.length;
	}
	
	public double stdDev(double[] data) {
		double sum = 0.0;
		double avg = mean(data);
		for(int i = 0; i < data.length; i++) {
			sum += (data[i] - avg) * (data[i] - avg);
		}
		
		return Math.sqrt(sum / data.length);
	}

	private double[] applySoftmax(double[] x) {
	    double[] result = new double[x.length];
	    double sum = 0.0;
	    
	    for(int i = 0; i < x.length; i++) {
	        result[i] = Math.exp(x[i]);
	        sum += result[i];
	    }
	    
	    for(int i = 0; i < x.length; i++) {
	        result[i] /= sum;
	    }
	    
	    return result;
	}
	
	
	public void initialize() {
		for(int i = 0; i < layers.length; i++) layers[i].initialize();
	}
	
	private double calculateLoss(double[] output, double[] expectedOutput) {
		
		double res = 0.0;
		
		for(int i = 0; i < layers.length; i++) {
			Node[] nodes = layers[i].nodes;
			for(int j = 0; j < nodes.length; j++) {
				double[] weights = nodes[j].weights;
				for(int k = 0; k < nodes[j].weights.length; k++) {
					res += weights[k] * weights[k];
				}
			}
		}
		
		switch(loss){
			case "MSE":
				for(int i = 0; i < output.length; i++) {
					res += (output[i] - expectedOutput[i]) * (output[i] - expectedOutput[i]);
				}
				
				res /= 2;
				break;
				
			case "Logistic":				
				for(int i = 0; i < output.length; i++) {
					res += -expectedOutput[i] * Math.log(output[i] + 1e-15) + (1 - expectedOutput[i]) * Math.log(1 - output[i] + 1e-15);
				}
				break;
								
			case "Softmax":
				double denom = 0.0;
				for(int i = 0; i < output.length; i++) denom += Math.exp(output[i]);
				
				 for (int i = 0; i < output.length; i++) {
			        if (expectedOutput[i] == 1.0) {
			            res = -Math.log(Math.exp(output[i])/denom + 1e-15); // Add small epsilon to avoid log(0)
			            break;
			        }
			    }
				
				 break;
		}
		
		return res;
	}
	
	private double calculateLoss(double output, double expectedOutput) {
		
		double res = 0.0;
		
		switch(loss){
			case "MSE":
				res = (output - expectedOutput) * (output - expectedOutput) / 2;
				break;
				
			case "Logistic":				
				res += -expectedOutput * Math.log(output + 1e-15) + (1 - expectedOutput) * Math.log(1 - output + 1e-15);
				break;
		
		}
		
		return res;
	}
	
	public double[][] transpose(double[][] x){
		int r = x.length;
		int c = x[0].length;
		
		double[][] xT = new double[c][r];
		
		for(int i = 0; i < c; i++) {
			for(int j = 0; j < r; j++) {
				xT[i][j] = x[j][i];
			}
		}
		
		return xT;
		
		
	}
	
	
	
}
