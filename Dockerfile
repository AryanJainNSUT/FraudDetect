FROM nikolaik/python-nodejs:python3.10-nodejs18

# Set the working directory
WORKDIR /app

# Copy all files into the container
COPY . .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Install Node.js dependencies
RUN npm install

# Expose the port the app runs on
EXPOSE 3000

# Start the Express server
CMD ["node", "server.js"]
