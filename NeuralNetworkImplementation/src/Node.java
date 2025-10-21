
public class Node {
	
	double[] weights;
	double bias;
	String activation;
	
	double output;
	double input[];

	public Node(double[] w, double b, String a) {
		this.weights = w;
		this.bias = b;
		this.activation = a;
	}
	
	public Node(double[] w, double b) {
		this.weights = w;
		this.bias = b;
		this.activation = "linear";
	}
	
	public double calculateOutput(double[] input) {
		this.input = input;
		output = applyActivation(dotProduct(input, this.weights)+ this.bias);
		return applyActivation(dotProduct(input, this.weights)+ this.bias);
	}
	
	private double applyActivation(double output) {
		
		double res = 0;
		
		switch(activation) {
			case "sigmoid":
				res = 1 / (1 + Math.exp(-output));
				break;
				
			case "relu":
				res = Math.max(0, output);
				break;
				
			case "linear":
				res = output;
				break;
		}
		
		return res;
		
	}
	
	public double backPropHidden(double[] prevDelta, double[] nextWeights, double learningRate, double regularizationConstant) {
		
		double delta = 0.0;
		double dW = 0.0;

		
		for(int i = 0; i < prevDelta.length; i++) {
			delta += prevDelta[i] * nextWeights[i];
		}
		
		delta *= activationDeriv(output);
		
		for(int i = 0; i < weights.length; i++) {
			dW = delta * input[i] + regularizationConstant * weights[i];
			weights[i] -= learningRate * dW;
		}
		
		bias -= learningRate * delta;
		
		return delta;		
		
	}
	
	public double backPropOutput(double error, double learningRate, double regularizationConstant) {
		double delta = error * activationDeriv(output);
		double dW = 0.0;
		
		
		for(int i = 0; i < weights.length; i++) {
			dW = delta * input[i] + regularizationConstant * weights[i];
			weights[i] -= learningRate * dW;
		}
		
		bias -= learningRate * delta;
		
		return delta;
		
	}
	
	private double activationDeriv(double x) {
		
		double res = 0.0;
		
		switch(activation) {
			case "sigmoid":
				res = x * (1 - x);
				break;
			
			case "relu":
				res = x >= 0? 1: 0;
				break;
				
			case "linear":
				res = 1;
				break;
		}
				
		return res;
		
	}
	
	private double dotProduct(double[] a, double[] b) {
		if(a.length != b.length) {
			throw new IllegalArgumentException("arrays must have the same length to calculate dot product");
		}
		
		double res = 0;
		
		for(int i = 0; i < a.length; i++) {
			res += a[i] * b[i];
		}
		
		return res;
	}
	
	
	

}
