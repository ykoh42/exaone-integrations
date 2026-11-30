package example;

import java.util.Map;

import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.openai.OpenAiChatOptions;
import org.springframework.ai.tool.annotation.Tool;
import org.springframework.boot.ApplicationRunner;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.context.annotation.Bean;

@SpringBootApplication
public class Application {

    public static void main(String[] args) {
        SpringApplication.run(Application.class, args);
    }

    @Bean
    ApplicationRunner run(ChatClient.Builder builder) {
        var options = OpenAiChatOptions.builder()
            .extraBody(Map.of("chat_template_kwargs", Map.of("preserve_thinking", true)));
        var client = builder.build();
        return args -> System.out.println(client.prompt()
            .options(options)
            .tools(new OrderTools())
            .user("Look up the status of order A-123 using the lookupOrder tool.")
            .call()
            .content());
    }

    public static class OrderTools {
        @Tool(description = "Look up the shipping status of an order by its ID.")
        public String lookupOrder(String orderId) {
            return "A-123".equals(orderId) ? "Preparing for shipment" : "Order not found";
        }
    }
}
